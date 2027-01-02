"""Rendering for agent consumption.

Most code-intelligence tools return JSON blobs. That is the wrong output format
when the caller is a language model: a 40-symbol JSON array costs several
thousand tokens of braces and repeated keys, and the model then has to reformat
it anyway.

So every view here is compact Markdown with a hard token budget, and every
truncation is *announced* -- an agent that knows it saw 20 of 87 results will
ask for more, whereas an agent handed a silently truncated list will confidently
conclude the other 67 do not exist.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from cartograph.models import PRECISION_FLOOR, Neighbour, Symbol
from cartograph.service import Architecture, BlastRadius, FileSummary, SymbolDetail

#: Rough but stable: ~4 characters per token for source-like English.
CHARS_PER_TOKEN = 4

DEFAULT_BUDGET = 1200


class TokenBudget:
    """Append-only line buffer that stops before it blows a token budget."""

    def __init__(self, max_tokens: int = DEFAULT_BUDGET) -> None:
        self.max_chars = max_tokens * CHARS_PER_TOKEN
        self.used = 0
        self.lines: list[str] = []
        self.dropped = 0

    @property
    def exhausted(self) -> bool:
        return self.used >= self.max_chars

    def add(self, line: str = "") -> bool:
        cost = len(line) + 1
        if self.used + cost > self.max_chars:
            self.dropped += 1
            return False
        self.lines.append(line)
        self.used += cost
        return True

    def _block(self, line: str) -> None:
        # Charge the separator and the content separately, even at the limit.
        self.add()
        self.add(line)

    def add_all(self, lines: Iterable[str]) -> int:
        added = 0
        for line in lines:
            if not self.add(line):
                break
            added += 1
        return added

    def render(self) -> str:
        out = "\n".join(self.lines).rstrip()
        if self.dropped:
            out += (
                f"\n\n_(output truncated at ~{self.max_chars // CHARS_PER_TOKEN} tokens; "
                f"{self.dropped}+ lines omitted -- narrow the query or raise `limit`)_"
            )
        return out


# ---------------------------------------------------------------------------
# symbols
# ---------------------------------------------------------------------------


def symbols_table(
    symbols: Sequence[Symbol], *, total: int | None = None, budget: int = DEFAULT_BUDGET
) -> str:
    buf = TokenBudget(budget)
    if not symbols:
        return "No matching symbols. Try `search_code` for a full-text search."
    buf.add(
        f"**{len(symbols)} match{'es' if len(symbols) != 1 else ''}**"
        + (f" of {total}" if total and total > len(symbols) else "")
    )
    buf.add()
    for sym in symbols:
        buf.add(f"- `{sym.qualname}` · {sym.kind} · {sym.location}")
        if sym.signature:
            buf.add(f"  `{_trim(sym.signature, 110)}`")
        if sym.docstring:
            buf.add(f"  {_first_line(sym.docstring, 110)}")
    return buf.render()


def symbol_detail_md(detail: SymbolDetail, *, budget: int = 1600) -> str:
    buf = TokenBudget(budget)
    sym = detail.symbol
    buf.add(f"## `{sym.qualname}`")
    buf.add(f"{sym.kind} · {sym.location}–{sym.end_line} · {sym.lang} · rank {sym.rank:.4f}")
    if sym.signature:
        buf._block(f"```\n{_trim(sym.signature, 300)}\n```")
    if sym.docstring:
        buf._block(_trim(sym.docstring, 400))
    if detail.members:
        buf._block("**Members**")
        buf.add_all(f"- `{m.name}` ({m.kind}) L{m.start_line}" for m in detail.members[:20])
    if detail.callers:
        buf._block(f"**Called by** ({len(detail.callers)})")
        buf.add_all(_neighbour_lines(detail.callers[:15]))
    if detail.callees:
        buf._block(f"**Calls** ({len(detail.callees)})")
        buf.add_all(_neighbour_lines(detail.callees[:15]))
    if detail.source:
        buf._block(f"```{_fence_lang(sym.lang)}")
        buf.add(detail.source)
        buf.add("```")
    return buf.render()


def neighbour_tree(
    root: Symbol,
    neighbours: Sequence[Neighbour],
    *,
    direction: str,
    budget: int = DEFAULT_BUDGET,
) -> str:
    """Depth-indented call tree with confidence and provenance."""
    buf = TokenBudget(budget)
    arrow = "callers of" if direction == "up" else "callees of"
    buf.add(f"**{arrow} `{root.qualname}`** ({root.location})")
    if not neighbours:
        buf._block(
            "_No edges at this confidence. Lower `min_confidence` (0.3 for recall) "
            "or widen `depth`; a symbol with no callers may also be an entry point._"
        )
        return buf.render()
    buf.add()
    for item in neighbours:
        indent = "  " * (item.depth - 1)
        flag = _confidence_flag(item.confidence)
        buf.add(
            f"{indent}- `{item.symbol.qualname}` · {item.symbol.location} "
            f"· d{item.depth} {flag}{item.confidence:.2f} ({item.reason})"
        )
    low = sum(1 for n in neighbours if n.confidence < PRECISION_FLOOR)
    if low:
        buf._block(f"_{low} edge(s) below 0.5 confidence — name-resolved, verify before acting._")
    return buf.render()


def _neighbour_lines(neighbours: Sequence[Neighbour]) -> list[str]:
    return [
        f"- `{n.symbol.qualname}` · {n.symbol.location} · {n.confidence:.2f} ({n.reason})"
        for n in neighbours
    ]


# ---------------------------------------------------------------------------
# blast radius
# ---------------------------------------------------------------------------


def _test_line(br: BlastRadius, path: str, *, site: bool = True) -> str:
    line = f"- `{path}`"
    evidence = br.test_evidence.get(path)
    if evidence is None:
        return line
    if isinstance(evidence, int):
        line += " · direct import" if evidence == 1 else f" · {evidence} import hops"
        if site and (step := br.test_imports.get(path)):
            line += f" · indexed L{step.line}"
            if evidence > 1 and step.target.isprintable() and "`" not in step.target:
                line += f" via `{step.target}`"
        return line
    distance = "direct call" if evidence.depth == 1 else f"{evidence.depth} call hops"
    return (
        f"{line} · {distance} · `{evidence.caller}` L{evidence.line} "
        f"· first hop {evidence.reason} · path minimum {evidence.confidence:.2f}"
    )


def blast_radius_md(br: BlastRadius, *, budget: int = 1600) -> str:
    buf = TokenBudget(budget)
    buf.add(f"## Blast radius — {br.kind} `{br.target}`")
    buf._block(
        f"{len(br.files)} dependent file(s), {len(br.symbols)} affected symbol(s), "
        f"{len(br.tests)} test file(s)."
    )
    if br.truncated:
        buf.add("_File or symbol details limited. Test suggestions use the full search depth._")
    if br.tests:
        buf.add()
        shown = br.tests[:25]
        note = f" (up to {len(shown)} of {len(br.tests)})" if len(shown) < len(br.tests) else ""
        buf.add(f"**Tests to run first**{note}")
        lines = [_test_line(br, path) for path in shown]
        # Drop import sites before distances, and distances before test paths.
        room = buf.max_chars - buf.used
        if br.test_imports and sum(len(line) + 1 for line in lines) > room:
            lines = [_test_line(br, path, site=False) for path in shown]
        if sum(len(line) + 1 for line in lines) > room:
            lines = [f"- `{path}`" for path in shown]
        buf.add_all(lines)
    elif br.kind == "symbol":
        buf._block(
            "_No tests found through calls. Try the defining file's repo-relative path "
            "to look for tests that import it. Check the returned path._"
        )
    elif not br.files and not br.symbols:
        buf._block("_No importers or callers found in this search._")
    if br.files:
        buf.add()
        relation = "import" if br.kind == "file" else "call"
        buf.add(f"**Dependent files** (by {relation} distance)")
        buf.add_all(
            f"- `{path}` · d{depth}{' · test' if is_test else ''}"
            for path, depth, is_test in br.files[:30]
        )
    if br.symbols:
        buf._block("**Affected symbols**")
        buf.add_all(_neighbour_lines(br.symbols[:25]))
    buf._block(
        "_Recall-first view (min_confidence 0.3). Static analysis can miss tests. "
        "Keep running the full CI suite._"
    )
    return buf.render()


# ---------------------------------------------------------------------------
# architecture
# ---------------------------------------------------------------------------


def architecture_md(arch: Architecture, *, budget: int = 2000, mermaid: bool = True) -> str:
    buf = TokenBudget(budget)
    counts = arch.counts
    buf.add("## Architecture overview")
    buf.add()
    langs = ", ".join(f"{lang} {n}" for lang, n in arch.by_lang.items())
    buf.add(
        f"{counts['files']} files · {counts['lines']:,} lines · {counts['symbols']} symbols "
        f"· {counts['edges']} edges over {counts['call_sites']} call sites · {langs}"
    )

    if arch.cycles:
        buf._block(f"**⚠ {len(arch.cycles)} import cycle(s)**")
        for cycle in arch.cycles[:5]:
            buf.add(f"- {' → '.join(cycle[:6])}{' → …' if len(cycle) > 6 else ''}")
    else:
        buf._block("**No import cycles.** The module graph is a DAG.")

    if arch.modules:
        buf._block("**Largest modules**")
        buf.add_all(
            f"- `{name}` · {files} file(s), {syms} symbols, layer {arch.layers.get(name, 0)}"
            for name, files, syms in arch.modules[:12]
        )

    if arch.hotspots:
        buf._block("**Hotspots** (highest PageRank — change these carefully)")
        buf.add_all(
            f"- `{sym.qualname}` · {sym.location} · fan-in {fan_in} · rank {sym.rank:.4f}"
            for sym, fan_in in arch.hotspots[:10]
        )

    if arch.entry_points:
        buf._block("**Entry points** (exported, nothing in-repo calls them)")
        buf.add_all(f"- `{sym.qualname}` · {sym.location}" for sym in arch.entry_points[:8])

    if mermaid and arch.edges:
        buf._block(mermaid_modules(arch.edges, arch.cycles))
    return buf.render()


def mermaid_modules(
    edges: Sequence[tuple[str, str, int]],
    cycles: Sequence[Sequence[str]] = (),
    *,
    limit: int = 25,
) -> str:
    """A Mermaid flowchart of the module graph, cycle members highlighted."""
    in_cycle = {name for cycle in cycles for name in cycle}
    top = sorted(edges, key=lambda e: -e[2])[:limit]
    ids: dict[str, str] = {}

    def node_id(name: str) -> str:
        if name not in ids:
            ids[name] = f"m{len(ids)}"
        return ids[name]

    lines = ["```mermaid", "flowchart LR"]
    for src, dst, weight in top:
        label = "-->" if weight == 1 else f"-- {weight} -->"
        lines.append(f'  {node_id(src)}["{_short(src)}"] {label} {node_id(dst)}["{_short(dst)}"]')
    for name, ident in ids.items():
        if name in in_cycle:
            lines.append(f"  class {ident} cyc;")
    if in_cycle:
        lines.append("  classDef cyc fill:#fde68a,stroke:#b45309,color:#1f2937;")
    if len(edges) > limit:
        lines.append(f"  %% showing {limit} of {len(edges)} module edges by weight")
    lines.append("```")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# files & stats
# ---------------------------------------------------------------------------


def file_summary_md(fs: FileSummary, *, budget: int = 1400) -> str:
    buf = TokenBudget(budget)
    buf.add(f"## `{fs.path}`")
    buf.add(
        f"{fs.lang} · {fs.lines} lines · {len(fs.symbols)} symbols"
        + (" · test file" if fs.is_test else "")
    )

    if fs.symbols:
        buf._block("**Defines**")
        buf.add_all(
            f"- L{s.start_line}–{s.end_line} `{s.name}` ({s.kind})"
            + (f" — {_first_line(s.docstring, 80)}" if s.docstring else "")
            for s in fs.symbols[:40]
        )

    internal = [(m, t) for m, t, ext in fs.imports if not ext and t]
    external = sorted({m for m, _, ext in fs.imports if ext})
    if internal:
        buf._block("**Imports (in-repo)**")
        buf.add_all(f"- `{target}`" for _, target in dict(internal).items())
    if external:
        buf._block(f"**Imports (external)**: {', '.join(f'`{m}`' for m in external[:20])}")
    if fs.imported_by:
        buf._block(f"**Imported by** ({len(fs.imported_by)})")
        buf.add_all(f"- `{path}`" for path in fs.imported_by[:20])
    return buf.render()


def stats_md(stats: dict[str, Any]) -> str:
    buf = TokenBudget(900)
    buf.add("## Index stats")
    buf._block(f"- root: `{stats.get('root')}`")
    buf.add(f"- indexed at: {stats.get('indexed_at')}")
    buf.add(f"- db: `{stats.get('db_path')}` ({_bytes(int(stats.get('db_bytes') or 0))})")
    buf.add(f"- files: {stats.get('files')} · lines: {int(stats.get('lines') or 0):,}")
    buf.add(f"- symbols: {stats.get('symbols')} · references: {stats.get('refs')}")
    buf.add(
        f"- edges: {stats.get('edges')} "
        f"({float(stats.get('resolution_rate') or 0) * 100:.1f}% resolved overall, "
        f"{float(stats.get('internal_resolution_rate') or 0) * 100:.1f}% of in-repo call sites; "
        f"{stats.get('external_sites')} point at third-party code)"
    )
    by_lang = stats.get("by_lang")
    if isinstance(by_lang, dict):
        buf.add(f"- languages: {', '.join(f'{k} {v}' for k, v in by_lang.items())}")
    by_kind = stats.get("by_kind")
    if isinstance(by_kind, dict):
        buf.add(f"- kinds: {', '.join(f'{k} {v}' for k, v in by_kind.items())}")
    reasons = stats.get("edge_reasons")
    if isinstance(reasons, dict):
        buf._block("**Edge resolution by rule**")
        for reason, count in sorted(reasons.items(), key=lambda kv: -int(kv[1])):
            buf.add(f"- {reason}: {count}")
    return buf.render()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fence_lang(lang: str) -> str:
    return lang if lang in {"python", "typescript", "tsx", "javascript", "go"} else ""


def _trim(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _first_line(text: str | None, limit: int) -> str:
    if not text:
        return ""
    return _trim(text.strip().splitlines()[0], limit)


def _short(name: str, limit: int = 28) -> str:
    if len(name) <= limit:
        return name
    return "…" + name[-(limit - 1) :]


def _confidence_flag(confidence: float) -> str:
    if confidence >= 0.9:
        return ""
    return "~" if confidence >= PRECISION_FLOOR else "?"


def _bytes(size: int) -> str:
    step = 1024.0
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < step:
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= step
    return f"{value:.1f}TB"
