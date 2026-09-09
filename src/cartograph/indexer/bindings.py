"""Local type inference.

The single largest class of unresolvable call is ``receiver.method()`` — you
cannot know that ``self.conn.execute(...)`` means ``sqlite3.Connection.execute``
without knowing what ``conn`` is. Before this module, every such call fell into
one bucket: `unresolved`, which on a typical repo is the *majority* of edges and
tells an agent nothing.

So we infer the receiver's type from three shallow, high-confidence sources:

===================  ==========================================
annotation           ``def f(store: GraphStore)``, ``conn: Conn``
constructor          ``store = GraphStore(...)``
alias                ``self.store = store`` (chased transitively)
===================  ==========================================

Deliberately *not* implemented: return-type propagation, generics, control-flow
merging, cross-module dataflow. Those need a real type checker, and a wrong type
is far worse than an absent one here — it produces a confident edge pointing at
the wrong function, which an agent will then act on. Anything we cannot infer
stays unbound, and the resolver leaves it unresolved rather than guessing.

Scoping mirrors the extractor's containment trick: a binding belongs to the
nearest enclosing definition, and ``self.x`` bindings are lifted to the
enclosing *class* so a value assigned in ``__init__`` is visible from every
method.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tree_sitter import Node, QueryCursor

from cartograph.indexer.languages import LanguageAdapter, _text

#: `self` in Python, `this` in JS/TS. A receiver rooted at one of these is an
#: instance attribute and belongs to the class, not to the method it sits in.
SELF_NAMES = frozenset({"self", "this", "cls"})

#: How many alias hops to chase before giving up. Two is plenty for
#: `self.x = x` patterns and stops a pathological cycle dead.
_MAX_ALIAS_HOPS = 4

#: How far to walk an attribute chain (`store.conn.execute` -> Store -> Conn).
#: Two hops covers the shapes that actually occur; more would mostly be a way
#: to compound a single wrong guess.
_MAX_CHAIN_HOPS = 2

#: A type name we are willing to emit. Anything that survives normalisation but
#: is not a plain (possibly dotted) identifier -- `func(int)error`, `chan T`,
#: `{a: string}` -- is a type *expression* we did not fully understand, and the
#: rule is to stay silent rather than hand the resolver a mangled name.
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

#: Type names that name a shape rather than a symbol. Binding to these would
#: only produce a receiver the resolver can never match anyway.
_NOT_A_TYPE = frozenset(
    {
        "None",
        "none",
        "Any",
        "object",
        "null",
        "undefined",
        "unknown",
        "never",
        "void",
        "any",
        "self",
        "this",
    }
)


@dataclass(slots=True)
class TypeEnv:
    """Variable name -> type name, keyed by the scope that owns the binding.

    ``scopes[None]`` is module level. A lookup walks outward from the innermost
    scope, so a local shadows an attribute shadows a module global — the same
    order the language itself resolves names in.
    """

    scopes: dict[str | None, dict[str, str]] = field(default_factory=dict)

    def bind(self, scope: str | None, name: str, type_name: str) -> None:
        # First binding wins: a variable reassigned to a different type is
        # exactly the case we refuse to guess about.
        self.scopes.setdefault(scope, {}).setdefault(name, type_name)

    def lookup(self, scope: str | None, name: str, _hops: int = 0) -> str | None:
        for candidate in _enclosing_scopes(scope):
            found = self.scopes.get(candidate, {}).get(name)
            if found:
                return found

        # `this.conn` where the class declared a bare field `conn`. _bind does
        # the mirror image for `self.conn = ...`; between them, a field is
        # findable under whichever form the call site happens to use.
        head, _, rest = name.partition(".")
        if rest and head in SELF_NAMES and _hops < _MAX_CHAIN_HOPS:
            found = self.lookup(scope, rest, _hops + 1)
            if found:
                return found

        # Walk an attribute chain: `store.conn` is a Conn when `store` is a
        # Store and Store binds `conn` to Conn. The second step is deliberately
        # an *exact* scope lookup rather than an outward walk -- falling back to
        # module scope here would let an unrelated global named `conn` answer a
        # question about Store's fields, which is precisely the confident-and-
        # wrong answer this module exists to avoid.
        if "." in name and _hops < _MAX_CHAIN_HOPS:
            head, tail = name.split(".", 1)
            head_type = self.lookup(scope, head, _hops + 1)
            if head_type and head_type != name:
                return self._exact(head_type, tail, _hops + 1)
        return None

    def _exact(self, scope: str | None, name: str, hops: int) -> str | None:
        found = self.scopes.get(scope, {}).get(name)
        if found:
            return found
        if "." in name and hops < _MAX_CHAIN_HOPS:
            head, tail = name.split(".", 1)
            head_type = self._exact(scope, head, hops + 1)
            if head_type:
                return self._exact(head_type, tail, hops + 1)
        return None

    def __len__(self) -> int:
        return sum(len(v) for v in self.scopes.values())


def _enclosing_scopes(scope: str | None) -> list[str | None]:
    """`A.b.c` -> ['A.b.c', 'A.b', 'A', None] — innermost first."""
    out: list[str | None] = []
    current = scope
    while current:
        out.append(current)
        current = current.rsplit(".", 1)[0] if "." in current else None
    out.append(None)
    return out


def collect(
    adapter: LanguageAdapter,
    root: Node,
    source: bytes,
    scope_of: object,
) -> TypeEnv:
    """Build the type environment for one file.

    ``scope_of`` maps a node to the local qualname of its enclosing definition
    (the extractor already computes this; we reuse it rather than recomputing
    containment).
    """
    env = TypeEnv()
    # (scope the binding lives in, target, source name, scope of the statement).
    # The last field matters: `self.conn = conn` is *stored* on the class but
    # must be *resolved* from inside the method, where `conn` is in scope.
    aliases: list[tuple[str | None, str, str, str | None]] = []

    for query in adapter.queries():
        for _pattern, captures in QueryCursor(query).matches(root):
            target_node = _first(captures, "bind.target")
            if target_node is None:
                continue

            target = _normalise(_text(target_node, source))
            if not target:
                continue
            enclosing = scope_of(target_node)  # type: ignore[operator]
            scope = _scope_for(target, enclosing)

            if (type_node := _first(captures, "bind.type")) is not None:
                if type_name := _type_name(_text(type_node, source)):
                    _bind(env, scope, target, type_name)
            elif (ctor_node := _first(captures, "bind.ctor")) is not None:
                if ctor := _type_name(_text(ctor_node, source)):
                    _bind(env, scope, target, ctor)
            elif (alias_node := _first(captures, "bind.alias")) is not None:
                aliases.append((scope, target, _text(alias_node, source), enclosing))

    _resolve_aliases(env, aliases)
    return env


def _resolve_aliases(env: TypeEnv, aliases: list[tuple[str | None, str, str, str | None]]) -> None:
    """Chase ``self.x = x`` through to whatever ``x`` was bound to.

    Repeated to a fixed point (bounded) because an alias may point at another
    alias — ``self.a = b; b = Foo()`` in either textual order.
    """
    for _ in range(_MAX_ALIAS_HOPS):
        progressed = False
        for scope, target, source_name, statement_scope in aliases:
            if env.lookup(scope, target):
                continue
            # Resolve the value from where the assignment was written, then
            # store the result on the (possibly lifted) target scope.
            if resolved := env.lookup(statement_scope, source_name):
                _bind(env, scope, target, resolved)
                progressed = True
        if not progressed:
            return


def _bind(env: TypeEnv, scope: str | None, target: str, type_name: str) -> None:
    """Record a binding under every name it can legitimately be asked about.

    ``self.conn`` is written that way inside the class, but seen as ``conn``
    when something outside asks "what is a Store's `conn`?" during chain
    resolution. Both keys land in the class's scope so either question is
    answerable, and neither leaks outside it.
    """
    env.bind(scope, target, type_name)
    head, _, rest = target.partition(".")
    if rest and head in SELF_NAMES:
        env.bind(scope, rest, type_name)


def _scope_for(target: str, enclosing: str | None) -> str | None:
    """Where a binding lives.

    ``self.conn`` assigned inside ``GraphStore.__init__`` belongs to
    ``GraphStore``, so every method can see it. Anything else belongs to the
    definition it was written in.
    """
    root_name = target.split(".", 1)[0]
    if root_name in SELF_NAMES and enclosing and "." in enclosing:
        return enclosing.rsplit(".", 1)[0]
    if root_name in SELF_NAMES:
        return enclosing
    return enclosing


def _normalise(text: str) -> str:
    """Collapse whitespace in a target expression, e.g. `self . conn`."""
    return "".join(text.split())


def _type_name(text: str) -> str | None:
    """Reduce a type expression to a bare type name, or refuse.

    ================  ==========  ==================================
    ``list[Foo]``     -> ``list``  a list, not a Foo
    ``Foo | None``    -> ``Foo``   "a Foo, possibly missing"
    ``*Store``        -> ``Store`` Go pointer
    ``Array<Foo>``    -> ``Array`` TS generic
    ``Foo | Bar``     -> *None*    a real union: refuse to pick
    ``func() error``  -> *None*    understood too poorly to name
    ================  ==========  ==================================
    """
    cleaned = "".join(text.split()).strip("\"'")
    # Leading decorations that do not change *which* type this is:
    #   Go pointers/addresses (`*Store`, `&Store`), a TS annotation's colon.
    cleaned = cleaned.lstrip("*&:")
    if not cleaned:
        return None

    # Strip a subscript or type-argument list: `list[Foo]` is a list, not a Foo.
    cleaned = cleaned.split("[", 1)[0].split("<", 1)[0]

    if "|" in cleaned:
        parts = [p for p in cleaned.split("|") if p and p not in _NOT_A_TYPE]
        if len(parts) != 1:
            return None  # a real union: refuse to pick
        cleaned = parts[0]

    if not cleaned or cleaned in _NOT_A_TYPE or not _IDENT.match(cleaned):
        return None
    return cleaned


def _first(captures: dict[str, list[Node]], name: str) -> Node | None:
    nodes = captures.get(name)
    return nodes[0] if nodes else None
