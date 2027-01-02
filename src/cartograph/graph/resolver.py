"""Turn raw references into graph edges.

This is the honest core of the project. Without a type checker you cannot know
that ``store.who_calls()`` means ``GraphStore.who_calls``; you can only rank
hypotheses. So instead of pretending, Cartograph runs an ordered rule cascade
and stamps every edge with the rule that produced it plus a confidence:

    rule                confidence  intuition
    ------------------  ----------  --------------------------------------------
    inferred-type         0.97      the receiver's type was inferred locally
    same-file             0.95      the definition is right there in scope
    import                0.90      the file explicitly imported this name
    receiver-type         0.85      `Foo.bar()` where `Foo` is a known container
    same-module           0.75      sibling file in the same package
    unique-global         0.60      one repo symbol has this name, bare call site
    name-only             0.45      one match, but on an untyped receiver
    ambiguous             <=0.40    N candidates, kept as N edges at 1/N each
    external              0.00      rooted at a third-party/stdlib import
    unresolved            0.00      genuinely unknown (dynamic, or a typed method)

Separating `external` from `unresolved` matters for honesty: on a typical repo
most "unresolved" call sites are just `typer.Option` or `sqlite3.execute`, and
lumping them together makes the coverage number look far worse than it is. The
metric that means something is *internal* resolution -- edges that could have
landed on a repo symbol and did.

Callers pick their own operating point: `who_calls` defaults to >=0.5 (precision
first, because an agent will *act* on the answer) while `blast_radius` drops to
0.3 (recall first, because a missed impacted test is the expensive mistake).

Resolution is a pure function of (references x symbols) and is recomputed in
full on every index run -- see the note in schema.sql on why that matters for
incremental correctness.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from cartograph.graph.store import GraphStore, RawRef, SymbolRow
from cartograph.indexer.bindings import SELF_NAMES
from cartograph.indexer.extract import NOISE_CALLEES
from cartograph.models import PRECISION_FLOOR

#: (src_id, dst_id, dst_name, kind, line, confidence, reason)
EdgeTuple = tuple[int, int | None, str, str, int, float, str]

#: Ordered the same way the cascade tries them, and that is not a coincidence:
#: a rule that runs earlier must also be trusted more, or the resolver would be
#: overruling stronger evidence with weaker.
CONFIDENCE = {
    "inferred-type": 0.97,
    "receiver-type": 0.96,
    # Below a direct hit because a breadth-first walk of declared bases only
    # approximates C3 linearisation; above the locality rules because it is a
    # derivation from real `inherits` edges rather than a name match.
    "inherited": 0.955,
    "same-file": 0.95,
    "import": 0.90,
    "same-module": 0.75,
    "unique-global": 0.60,
    "name-only": 0.45,
    "unresolved": 0.0,
}

#: Ambiguous matches are split across candidates; never above this ceiling.
AMBIGUOUS_CEILING = 0.40
MAX_AMBIGUOUS_CANDIDATES = 3

_CONTAINER_KINDS = frozenset({"class", "interface", "struct", "enum"})
_TYPE_LIKE_KINDS = frozenset({"class", "interface", "struct", "enum", "type"})


@dataclass(slots=True)
class ResolutionReport:
    edges: int = 0
    #: See IndexStats: the denominator is call sites, not edges.
    call_sites: int = 0
    resolved_sites: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)
    #: References in module/top-level scope have no owning symbol to hang an
    #: edge off, so they are counted rather than silently discarded.
    module_level_dropped: int = 0

    @property
    def rate(self) -> float:
        return self.resolved_sites / self.call_sites if self.call_sites else 0.0


def report_from_store(store: GraphStore) -> ResolutionReport:
    """Rebuild the resolution summary from edges already on disk.

    Used when an index run skips resolution because nothing changed: the reported
    numbers must still describe the graph as stored. Lives here rather than on
    GraphStore so the dependency stays one-way -- the store must not import the
    resolver, or `cartograph cycles` (rightly) fails on our own source.
    """
    counts = store.counts()
    return ResolutionReport(
        edges=counts["edges"],
        call_sites=counts["call_sites"],
        resolved_sites=counts["resolved_sites"],
        by_reason=store.edge_reasons(),
    )


def resolve_imports(store: GraphStore) -> int:
    """Point each import row at the file it refers to, or mark it external."""
    from cartograph.indexer.languages import adapter_for_language

    modules = store.module_map()
    file_ids = store.file_ids()
    updates: list[tuple[int | None, int, int]] = []
    internal = 0

    for row in store.all_imports():
        adapter = adapter_for_language(row["importer_lang"])
        target: str | None = None
        if adapter is not None:
            from cartograph.indexer.languages import ImportSpec

            spec = ImportSpec(
                raw=row["module"], module=row["module"], symbol=row["symbol"], alias=row["alias"]
            )
            target = adapter.resolve_import(spec, row["importer_path"], modules)
        dst_id = file_ids.get(target) if target else None
        if dst_id is not None:
            internal += 1
        updates.append((dst_id, 0 if dst_id else 1, row["id"]))

    store.set_import_targets(updates)
    return internal


def resolve_references(store: GraphStore) -> ResolutionReport:
    """Rebuild the whole edge table from the staged references."""
    symbols = store.all_symbol_rows()
    refs = store.all_refs()
    imports = store.resolved_imports()

    # --- indexes ----------------------------------------------------------
    by_name: dict[str, list[SymbolRow]] = defaultdict(list)
    by_file: dict[int, dict[str, list[SymbolRow]]] = defaultdict(lambda: defaultdict(list))
    by_module: dict[str, dict[str, list[SymbolRow]]] = defaultdict(lambda: defaultdict(list))
    # Explicit and inferred receivers both use the class name as written.
    by_container: dict[str, dict[str, list[SymbolRow]]] = defaultdict(lambda: defaultdict(list))
    containers: dict[str, list[SymbolRow]] = defaultdict(list)

    module_by_file: dict[int, str] = {}
    for sym in symbols:
        module_by_file.setdefault(sym.file_id, sym.module)
        by_name[sym.name].append(sym)
        by_file[sym.file_id][sym.name].append(sym)
        by_module[sym.module][sym.name].append(sym)
        if sym.parent_name:
            by_container[sym.parent_name][sym.name].append(sym)
        if sym.kind in _CONTAINER_KINDS:
            containers[sym.name].append(sym)

    # file_id -> {local alias: (target_file_id, imported symbol name or None)}
    aliases: dict[int, dict[str, tuple[int | None, str | None]]] = defaultdict(dict)
    # file_id -> {names known to come from outside the repo}
    external_names: dict[int, set[str]] = defaultdict(set)
    conflicts: set[tuple[int, str]] = set()
    external_bindings: set[tuple[int, str]] = set()
    uncertain_bindings: set[tuple[int, str]] = set()
    # Python wildcard imports can overwrite an otherwise explicit binding.
    python_files = {s.file_id for s in symbols if s.lang == "python"} - {
        imp.file_id for imp in imports if imp.symbol is None and imp.alias is None
    }
    for imp in imports:
        key = imp.alias or imp.symbol
        if key:
            binding = (imp.file_id, key)
            # Plain `import a.b` and `import a.b as b` are stored identically,
            # but bind different names. Either name may conflict with an alias.
            if (
                imp.file_id in python_files
                and not imp.symbol
                and "." in imp.module
                and key == imp.module.rsplit(".", 1)[-1]
            ):
                uncertain_bindings.update((binding, (imp.file_id, imp.module.split(".", 1)[0])))
            target = (imp.dst_file_id, imp.symbol)
            if aliases[imp.file_id].get(key, target) != target or key in by_file[imp.file_id]:
                conflicts.add((imp.file_id, key))
            if imp.symbol and imp.dst_file_id is not None:
                # `from pkg import Store` can point to pkg/Store.py. That
                # imports the module, not a class it happens to define.
                source = imp.module.lstrip(".")
                actual = "." + module_by_file.get(imp.dst_file_id, "")
                if (
                    not source
                    or not actual.endswith(f".{source}")
                    or actual.endswith(f".{source}.{imp.symbol}")
                ):
                    conflicts.add((imp.file_id, key))
            aliases[imp.file_id][key] = target
            if imp.dst_file_id is None:
                external_names[imp.file_id].add(key)
                # `import a.b.c` binds the root name too.
                external_names[imp.file_id].add(imp.module.split(".", 1)[0].split("/", 1)[0])
                # An unresolved relative import may still be local.
                if imp.file_id in python_files:
                    if imp.module.startswith("."):
                        uncertain_bindings.add(binding)
                    else:
                        external_bindings.add(binding)
    # Unmapped imports can share the same (None, symbol) alias tuple. A
    # relative or ambiguous dotted row must veto an explicit candidate too.
    external_bindings.difference_update(conflicts, uncertain_bindings)

    # Container name -> the names it inherits from, straight out of the
    # `inherits` references the extractor already stages. As with by_container,
    # a base is written as the source spells it, not as a qualname.
    #
    # Built after the import indexes because a base that came from outside the
    # repo is worth recording separately: it is the difference between "this
    # method is nowhere" and "this method is unittest's".
    bases_of: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for ref in refs:
        if ref.kind != "inherits" or not ref.src_local:
            continue
        base = ref.dst_name.rsplit(".", 1)[-1]
        owner = ref.src_local.rsplit(".", 1)[-1]
        if base == owner:
            continue
        outside: frozenset[str] | set[str] = external_names.get(ref.file_id, frozenset())
        # Externality is recorded per *edge*, not per name, and that is the
        # whole point. Bare names collide: django has its own `TestCase`, so
        # collapsing `unittest.TestCase` onto it made `SimpleTestCase` look like
        # its own ancestor -- a false cycle that swallowed 35k call sites.
        is_external = base in outside or ref.dst_name.split(".", 1)[0] in outside
        entry = (base, is_external)
        if entry not in bases_of[owner]:
            bases_of[owner].append(entry)

    src_lookup = _source_symbol_index(symbols)

    edges: list[EdgeTuple] = []
    by_reason: dict[str, int] = defaultdict(int)
    call_sites = 0
    resolved_sites = 0
    dropped = 0

    for ref in refs:
        src_id = src_lookup.get((ref.file_id, ref.src_local))
        if src_id is None:
            # Top-level/module scope: there is no owning symbol to hang the edge
            # off. Counted, not silently dropped, so `stats` stays truthful.
            dropped += 1
            continue

        tail = ref.dst_name.rsplit(".", 1)[-1]
        receiver = ref.dst_name.rsplit(".", 1)[0] if "." in ref.dst_name else None
        prefer = _TYPE_LIKE_KINDS if ref.kind in ("inherits", "instantiates") else None

        if tail in NOISE_CALLEES:
            # Never let a missing Store.open fall through to an unrelated open.
            if not receiver or (ref.file_id, receiver) in conflicts:
                continue
            file_id, class_name = aliases[ref.file_id].get(receiver, (ref.file_id, receiver))
            if file_id is None or not class_name or (file_id, class_name) in conflicts:
                continue
            definitions = by_file[file_id].get(class_name, [])
            if len(definitions) != 1 or definitions[0].kind != "class":
                continue
            matches = [
                s
                for s in by_file[file_id].get(tail, [])
                if s.kind == "method" and s.qualname == f"{s.module}:{class_name}.{tail}"
            ]
            if len(matches) != 1:
                continue
            reason = "receiver-type"
        else:
            matches, reason = _rank_candidates(
                ref=ref,
                tail=tail,
                receiver=receiver,
                by_name=by_name,
                by_file=by_file,
                by_module=by_module,
                by_container=by_container,
                containers=containers,
                aliases=aliases,
                bases_of=bases_of,
                external_names=external_names,
                external_bindings=external_bindings,
                prefer_kinds=prefer,
                symbol_module=module_by_file.get(ref.file_id),
            )

        if not matches:
            root_name = ref.dst_name.split(".", 1)[0]
            known_external: frozenset[str] | set[str] = external_names.get(ref.file_id, frozenset())
            # `reason` may already be "external" because type inference
            # identified the receiver as third-party (`self.conn` where
            # `conn: sqlite3.Connection`). Don't downgrade that to unresolved --
            # "we know exactly what this is, and it isn't ours" is a different
            # and much more useful answer than "no idea".
            why = (
                "external"
                if reason == "external" or root_name in known_external or tail in known_external
                else "unresolved"
            )
            edges.append((src_id, None, ref.dst_name, ref.kind, ref.line, 0.0, why))
            by_reason[why] += 1
            call_sites += 1
            continue

        if reason == "ambiguous":
            share = min(AMBIGUOUS_CEILING, 1.0 / len(matches))
            for cand in matches[:MAX_AMBIGUOUS_CANDIDATES]:
                edges.append(
                    (src_id, cand.id, ref.dst_name, ref.kind, ref.line, share, "ambiguous")
                )
                by_reason["ambiguous"] += 1
            # One site, several candidates, and no answer: `share` is below the
            # precision floor by construction, so this counts as unresolved.
            call_sites += 1
        else:
            cand = matches[0]
            confidence = CONFIDENCE[reason]
            edges.append((src_id, cand.id, ref.dst_name, ref.kind, ref.line, confidence, reason))
            call_sites += 1
            resolved_sites += int(confidence >= PRECISION_FLOOR)
            by_reason[reason] += 1

    count = store.replace_edges(edges)
    return ResolutionReport(
        edges=count,
        call_sites=call_sites,
        resolved_sites=resolved_sites,
        by_reason=dict(by_reason),
        module_level_dropped=dropped,
    )


# ---------------------------------------------------------------------------
# the cascade
# ---------------------------------------------------------------------------


def _rank_candidates(
    *,
    ref: RawRef,
    tail: str,
    receiver: str | None,
    by_name: dict[str, list[SymbolRow]],
    by_file: dict[int, dict[str, list[SymbolRow]]],
    by_module: dict[str, dict[str, list[SymbolRow]]],
    by_container: dict[str, dict[str, list[SymbolRow]]],
    containers: dict[str, list[SymbolRow]],
    aliases: dict[int, dict[str, tuple[int | None, str | None]]],
    bases_of: dict[str, list[tuple[str, bool]]],
    external_names: dict[int, set[str]],
    external_bindings: set[tuple[int, str]],
    prefer_kinds: frozenset[str] | None,
    symbol_module: str | None,
) -> tuple[list[SymbolRow], str]:
    """Return (candidates, rule name). Rules are tried most-specific first."""
    # 0. The receiver's type was inferred locally. This is the strongest signal
    # available without a type checker: we are not matching a method *name*, we
    # are looking it up on a type we actually know. It also lets us say
    # "external" with confidence instead of "unresolved" -- `self.conn.execute`
    # where `conn: sqlite3.Connection` is not a mystery, it is stdlib.
    #
    # Owners identified along the way are remembered so rule 2 can walk their
    # bases. `pinned` is the subset we are sure names *this* type rather than
    # something that merely shares its name -- see the note on rule 2's refusal.
    owners: list[str] = []
    pinned: list[str] = []
    if ref.receiver_type:
        receiver_root = ref.receiver_type.split(".", 1)[0]
        # An explicit external Python binding must not match an unrelated
        # repository container solely because their type names have the same tail.
        if (ref.file_id, receiver_root) in external_bindings:
            return [], "external"
        owner = ref.receiver_type.rsplit(".", 1)[-1]
        members = by_container.get(owner, {}).get(tail, [])
        if members:
            return [_pick(members)], "inferred-type"
        if receiver_root in external_names.get(ref.file_id, frozenset()):
            return [], "external"
        owners.append(owner)
        if _names_one_container(owner, containers):
            pinned.append(owner)

    # 1. the receiver names a container outright: Foo.bar() / self.bar().
    #
    # This runs before the locality rules on purpose. `Klass.method()` in a file
    # that also defines `Other.method` is not a same-file tie to be broken by
    # sort order -- the call site already told us the owner, and locality must
    # not be allowed to overrule it.
    if receiver:
        receiver_tail = receiver.rsplit(".", 1)[-1]
        if receiver_tail in containers:
            members = by_container.get(receiver_tail, {}).get(tail, [])
            if members:
                return [_pick(members)], "receiver-type"
            owners.append(receiver_tail)
        if receiver_tail in SELF_NAMES:
            # Stay inside the enclosing container when we can name it.
            enclosing = (
                (ref.src_local or "").rsplit(".", 1)[0] if "." in (ref.src_local or "") else None
            )
            if enclosing:
                members = by_container.get(enclosing, {}).get(tail, [])
                if members:
                    lexical = _lexical_self_member(
                        ref, receiver, enclosing, tail, members, by_file.get(ref.file_id, {})
                    )
                    return [lexical or _pick(members)], "receiver-type"
                owners.append(enclosing)
                # `self` names the class this code is written in, so unless the
                # repo has two classes of that name, we know exactly whose
                # hierarchy we just searched.
                if _names_one_container(enclosing, containers):
                    pinned.append(enclosing)

    # 2. an owner we identified *inherits* the member.
    #
    # `self.method()` where `method` lives on a base class is the single most
    # common call shape in class-heavy Python, and until now it fell through to
    # the locality rules -- which is to say, to a name match. The `inherits`
    # edges needed to answer it properly were already in the graph.
    #
    # The walk is breadth-first over declared bases, which approximates Python's
    # C3 linearisation and matches it exactly for single inheritance. Diamonds
    # can pick a different branch than the interpreter would; that is why this
    # sits below a direct hit rather than beside one.
    for owner in owners:
        inherited = _inherited_member(owner, tail, by_container, bases_of)
        if inherited:
            return [_pick(inherited)], "inherited"

    # We searched a pinned owner's whole ancestry and the member is not on it.
    # What that means depends on where the ancestry ends.
    #
    # Only pinned owners get a verdict at all. A receiver that merely matched
    # some container's bare name might be a different type entirely -- gin has a
    # `render.JSON` struct and a `binding.JSON` variable -- and a wrong owner
    # that *suppresses* answers is worse than a wrong owner that offers one,
    # because there is nothing left for a later rule to correct.
    if pinned:
        verdicts = {_hierarchy_verdict(o, containers, bases_of) for o in pinned}
        # A hierarchy that runs out into third-party code explains the miss:
        # `self.assertEqual` in a Django test is `unittest.TestCase`'s, reached
        # through several in-repo base classes. Saying "external" there is the
        # same honesty as saying it for `json.loads`, and on django it accounts
        # for 35k of the 42k call sites that used to read as a shrug.
        if verdicts == {"external"}:
            return [], "external"
        # Every ancestor is in this repo and none of them has it: the answer is
        # genuinely not here, and a same-file name match would be inventing one.
        if verdicts == {"closed"}:
            return [], "unresolved"

    # Rules 0-2 are the only ones that can identify a receiver's owner, and they
    # all return as soon as they do. So any qualified call still being resolved
    # below this line has an owner we failed to name -- see _spans_owners for
    # why that forbids the locality rules from breaking a multi-owner tie.
    owner_unknown = receiver is not None

    # Only the locality rules need the repo-wide name index, which is why it is
    # built here rather than at the top: `self.assertEqual` matches no symbol in
    # django at all, and bailing out on that before rules 0-2 had run would have
    # thrown away the hierarchy verdict that explains it.
    global_matches = by_name.get(tail, [])
    if prefer_kinds:
        preferred = [s for s in global_matches if s.kind in prefer_kinds]
        if preferred:
            global_matches = preferred
    if not global_matches:
        return [], "unresolved"

    # 3. same file
    local = [s for s in by_file.get(ref.file_id, {}).get(tail, []) if s in global_matches]
    if local:
        if owner_unknown and _spans_owners(local):
            return _ordered(local), "ambiguous"
        return [_pick(local)], "same-file"

    # 4. explicit import in this file
    file_aliases = aliases.get(ref.file_id, {})
    for alias_key in filter(None, (receiver, tail)):
        entry = file_aliases.get(alias_key)
        if entry is None:
            continue
        target_file, imported_symbol = entry
        if target_file is not None:
            hit = [s for s in global_matches if s.file_id == target_file]
            if hit:
                return [_pick(hit)], "import"
            # `from mod import Klass` then `Klass.method()`
            if imported_symbol:
                members = by_container.get(imported_symbol, {}).get(tail, [])
                scoped = [s for s in members if s.file_id == target_file]
                if scoped:
                    return [_pick(scoped)], "import"

    # 5. same module (sibling files in the same package)
    if symbol_module:
        siblings = [
            s for s in by_module.get(symbol_module, {}).get(tail, []) if s in global_matches
        ]
        if siblings:
            if owner_unknown and _spans_owners(siblings):
                return _ordered(siblings), "ambiguous"
            return [_pick(siblings)], "same-module"

    # 6. unique repo-wide name.
    #
    # A *qualified* call whose receiver we could not type (`seen.add(...)`,
    # `buf.write(...)`) is a much weaker signal than a bare call: the receiver is
    # usually a local of some stdlib type, and matching on the method name alone
    # invents edges like `set.add -> TokenBudget.add`. Those get their own rule
    # below the 0.5 precision line, so they stay out of who_calls but still
    # contribute to recall-first blast_radius.
    if len(global_matches) == 1:
        return [global_matches[0]], "name-only" if receiver else "unique-global"

    # 7. ambiguous: keep several low-confidence edges rather than guessing one
    return _ordered(global_matches), "ambiguous"


def _lexical_self_member(
    ref: RawRef,
    receiver: str,
    enclosing: str,
    tail: str,
    members: list[SymbolRow],
    file_symbols: dict[str, list[SymbolRow]],
) -> SymbolRow | None:
    """Break a Python self/cls tie by lexical declaration, not runtime binding."""
    if (
        len(members) < 2
        or receiver not in {"self", "cls"}
        or ref.kind != "calls"
        or ref.receiver_type is not None
        or not ref.src_local
        or "." in enclosing
    ):
        return None

    def unique(local: str, kind: str) -> SymbolRow | None:
        matches = [
            s
            for s in file_symbols.get(local.rsplit(".", 1)[-1], [])
            if s.qualname == f"{s.module}:{local}"
        ]
        # Count all declarations before filtering by kind. Repeated definitions
        # do not identify one lexical owner or method.
        if len(matches) != 1 or matches[0].kind != kind or matches[0].lang != "python":
            return None
        return matches[0]

    owner = unique(enclosing, "class")
    source = unique(ref.src_local, "method")
    target = unique(f"{enclosing}.{tail}", "method")
    if (
        owner is not None
        and source is not None
        and target is not None
        and source.parent_name == enclosing
        and target.parent_name == enclosing
        and target in members
    ):
        return target
    return None


def _pick(candidates: list[SymbolRow]) -> SymbolRow:
    """Deterministic tie-break so a reindex never reshuffles the graph."""
    return sorted(candidates, key=lambda s: (len(s.qualname), s.qualname))[0]


def _ordered(candidates: list[SymbolRow]) -> list[SymbolRow]:
    return sorted(candidates, key=lambda s: (s.kind != "function", s.qualname))


def _names_one_container(name: str, containers: dict[str, list[SymbolRow]]) -> bool:
    """True when exactly one container in the repo answers to this name."""
    return len(containers.get(name, ())) == 1


def _inherited_member(
    owner: str,
    tail: str,
    by_container: dict[str, dict[str, list[SymbolRow]]],
    bases_of: dict[str, list[tuple[str, bool]]],
    limit: int = 32,
) -> list[SymbolRow]:
    """Find `tail` on `owner`'s ancestors, breadth-first over declared bases.

    Not `owner` itself: the caller has already tried that, and this rule is
    worth less precisely because it is one derivation removed. The visited set
    makes a cyclic or diamond hierarchy terminate instead of looping.
    """
    seen = {owner}
    queue = list(bases_of.get(owner, ()))
    while queue and len(seen) < limit:
        base, is_external = queue.pop(0)
        if base in seen or is_external:
            continue  # a third-party base has no members we could return
        seen.add(base)
        members = by_container.get(base, {}).get(tail, [])
        if members:
            return members
        queue.extend(bases_of.get(base, ()))
    return []


def _hierarchy_verdict(
    owner: str,
    containers: dict[str, list[SymbolRow]],
    bases_of: dict[str, list[tuple[str, bool]]],
    limit: int = 32,
) -> str:
    """What it means that `owner`'s ancestry does not define the member.

    ============  ==========================================================
    ``closed``    every ancestor is a container in this repo -- absence is
                  proof the member is not ours
    ``external``  the ancestry runs out into a third-party base, which is
                  where the member must live
    ``open``      an ancestor we cannot account for either way -- absence
                  proves nothing, so the cascade must go on
    ============  ==========================================================

    A class inheriting from `BaseModel` or `http.Handler` is the ``external``
    case; one inheriting from a name we simply never extracted is ``open``, and
    the difference matters because only the first two license a verdict.
    """
    seen = {owner}
    queue = list(bases_of.get(owner, ()))
    reaches_outside = False
    while queue and len(seen) < limit:
        base, is_external = queue.pop(0)
        if base in seen:
            continue
        if is_external:
            reaches_outside = True
            continue
        seen.add(base)
        if base in containers:
            queue.extend(bases_of.get(base, ()))
        else:
            return "open"
    if queue:
        return "open"  # hit the depth limit; we did not actually finish
    if reaches_outside:
        return "external"
    return "closed" if owner in containers else "open"


def _owner_of(symbol: SymbolRow) -> str | None:
    """The container a symbol is declared in, from its qualname."""
    local = symbol.qualname.split(":", 1)[-1]
    return local.rsplit(".", 1)[0] if "." in local else None


def _spans_owners(candidates: list[SymbolRow]) -> bool:
    """True when these candidates are members of more than one container.

    Being in the same file or package tells us *where* a name lives, not *whose*
    method it is. Go makes the difference stark -- nearly every type has a
    `Get`, a `Bind`, a `Render` -- so `_pick`ing one of them produces a
    confident, arbitrary and usually wrong edge. Measured on gin, this was 435
    call sites resolving to a coin-flip receiver at 0.8 confidence.

    Rule 0 is the only honest way to break that tie. Without an inferred type
    this is ambiguity, and the graph should say so.
    """
    owners = {_owner_of(s) for s in candidates}
    return len(owners) > 1


def _source_symbol_index(symbols: list[SymbolRow]) -> dict[tuple[int, str | None], int]:
    """(file_id, local qualname) -> symbol id, for attributing a reference."""
    index: dict[tuple[int, str | None], int] = {}
    for sym in symbols:
        local = sym.qualname.split(":", 1)[1] if ":" in sym.qualname else sym.qualname
        index[(sym.file_id, local)] = sym.id
    return index
