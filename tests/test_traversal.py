"""Traversal and impact analysis over the fixture repo's known structure.

The fixture's Python call chain is:

    api.handle -> core.build_engine -> Engine (instantiate)
    api.handle -> Engine.run -> Engine._prepare -> helpers.normalize
                            \\-> helpers.truncate -> helpers.normalize
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cartograph.indexer.pipeline import index_repo
from cartograph.service import BROAD, PRECISE, Cartograph


def names(items: object) -> set[str]:
    return {n.symbol.qualname for n in items}  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# lookup
# ---------------------------------------------------------------------------


def test_find_symbol_exact(graph: Cartograph) -> None:
    found = graph.find_symbol("normalize")
    assert any(s.qualname == "app.helpers:normalize" for s in found)


def test_find_symbol_filters_by_kind(graph: Cartograph) -> None:
    found = graph.find_symbol("Engine", kind="class")
    # Partial matching is intentional: `BaseEngine` is a legitimate hit here.
    assert {s.qualname for s in found} == {"app.core:Engine", "app.core:BaseEngine"}
    assert all(s.kind == "class" for s in found)
    # The exact match must still lead.
    assert found[0].qualname == "app.core:Engine"


def test_find_symbol_exact_flag_excludes_partial_matches(graph: Cartograph) -> None:
    found = graph.store.find_symbols("Engine", exact=True)
    assert {s.qualname for s in found} == {"app.core:Engine"}


def test_find_symbol_filters_by_language(graph: Cartograph) -> None:
    found = graph.find_symbol("send", lang="typescript")
    assert found
    assert all(s.lang == "typescript" for s in found)


def test_find_symbol_ranks_by_importance(graph: Cartograph) -> None:
    """`normalize` is called from several places; it should lead its matches."""
    found = graph.find_symbol("normalize")
    assert found[0].rank >= found[-1].rank


def test_selector_accepts_multiple_spellings(graph: Cartograph) -> None:
    target = graph.find_symbol("Engine", kind="class")[0]
    for selector in (
        str(target.id),
        "app.core:Engine",
        "Engine",
        "src/app/core.py:Engine",
        "helpers.py:normalize",
    ):
        assert graph.candidates(selector), f"selector {selector!r} resolved to nothing"


@pytest.mark.parametrize("other", ["pkg/fees.py", "old/pkg_fees.py"])
def test_path_selector_keeps_tests_on_the_requested_symbol(tmp_path: Path, other: str) -> None:
    (tmp_path / other).parent.mkdir()
    (tmp_path / other).write_text("def quote(): return 9\n")
    (tmp_path / "pkg_fees.py").write_text("def quote(): return 7\n")
    (tmp_path / "test_checkout.py").write_text(
        "from pkg_fees import quote\ndef test_price(): assert quote() == 7\n"
    )
    module = other.removesuffix(".py").replace("/", ".")
    (tmp_path / "test_shipping.py").write_text(
        f"from {module} import quote\n"
        "def test_local(): assert quote() == 9\n"
        "def test_remote(): assert quote() == 9\n"
    )
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        assert graph.candidates("quote", limit=1)[0].path == other
        assert graph.candidates("pkg_fees.py:quote", limit=1)[0].path == "pkg_fees.py"
        assert graph.blast_radius("pkg_fees.py:quote").tests == ["test_checkout.py"]


def test_path_selector_prefers_the_exact_local_name(tmp_path: Path) -> None:
    (tmp_path / "fees.py").write_text(
        "def quote(): pass\n"
        "def prequote(): pass\n"
        "def Quote(): pass\n"
        "class Fees:\n"
        "    def quote(self): pass\n"
        "    class Item:\n"
        "        def total(self): pass\n"
        "def use(): return prequote(), Quote(), Fees.quote(None)\n"
    )
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        assert graph.candidates("fees.py:quote", limit=1)[0].qualname == "fees:quote"
        assert graph.candidates("fees.py:Fees.quote")[0].qualname == "fees:Fees.quote"
        assert not graph.candidates("fees.py:ees.quote")
        for name in ("total", "Item.total", "Fees.Item.total"):
            assert graph.candidates(f"fees.py:{name}")[0].qualname == "fees:Fees.Item.total"


def test_exact_path_does_not_redirect_a_missing_symbol(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    (tmp_path / "fees.py").write_text("def prequote(): pass\n")
    (tmp_path / "old/fees.py").write_text("def quote(): pass\n")
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        assert graph.candidates("fees.py:quote") == []
        with pytest.raises(LookupError, match="no symbol"):
            graph.blast_radius("fees.py:quote")
        assert graph.candidates("old/fees.py:quote")[0].qualname == "old.fees:quote"


def test_search_matches_docstring_text(graph: Cartograph) -> None:
    hits = graph.search("Collapse whitespace")
    assert any(s.name == "normalize" for s in hits)


def test_search_survives_fts_syntax_characters(graph: Cartograph) -> None:
    """Agents paste odd strings; FTS5 must not raise on them."""
    for query in ("normalize()", 'a "quoted" thing', "AND OR NOT", "app.core:Engine", "*"):
        graph.search(query)  # must not raise


def test_missing_symbol_raises_lookup_error(graph: Cartograph) -> None:
    with pytest.raises(LookupError):
        graph.who_calls("definitely_not_a_symbol_xyz")


# ---------------------------------------------------------------------------
# call graph
# ---------------------------------------------------------------------------


def test_direct_callers(graph: Cartograph) -> None:
    _, callers = graph.who_calls("app.helpers:truncate", depth=1)
    assert "app.core:Engine.run" in names(callers)


def test_transitive_callers_report_increasing_depth(graph: Cartograph) -> None:
    _, callers = graph.who_calls("app.helpers:normalize", depth=3)
    by_name = {n.symbol.qualname: n.depth for n in callers}
    assert by_name["app.core:Engine._prepare"] == 1
    assert by_name["app.core:Engine.run"] == 2
    # handle reaches normalize only through run.
    assert by_name.get("app.api:handle", 99) >= 3


def test_depth_limit_is_respected(graph: Cartograph) -> None:
    _, shallow = graph.who_calls("app.helpers:normalize", depth=1)
    assert all(n.depth == 1 for n in shallow)


def test_callees(graph: Cartograph) -> None:
    _, callees = graph.calls("app.core:Engine.run", depth=1)
    reached = names(callees)
    assert "app.core:Engine._prepare" in reached
    assert "app.helpers:truncate" in reached


def test_confidence_filter_excludes_weak_edges(graph: Cartograph) -> None:
    _, precise = graph.who_calls("app.helpers:normalize", depth=3, min_confidence=PRECISE)
    _, broad = graph.who_calls("app.helpers:normalize", depth=3, min_confidence=BROAD)
    assert len(broad) >= len(precise)
    assert all(n.confidence >= PRECISE for n in precise)


def test_traversal_terminates_on_a_cycle(graph: Cartograph) -> None:
    """cycle_a <-> cycle_b would loop forever without the depth cap."""
    _, callers = graph.who_calls("app.cycle_a:a_side", depth=6)
    assert isinstance(callers, list)


def test_limit_caps_results(graph: Cartograph) -> None:
    _, callers = graph.who_calls("app.helpers:normalize", depth=4, limit=1)
    assert len(callers) == 1


def test_related_symbols_excludes_the_anchor(graph: Cartograph) -> None:
    root, related = graph.related("app.helpers:normalize")
    assert root.qualname == "app.helpers:normalize"
    assert root.qualname not in {s.qualname for s in related}


def test_related_symbols_surface_collaborators(graph: Cartograph) -> None:
    _, related = graph.related("app.helpers:normalize", limit=10)
    assert {s.qualname for s in related} & {
        "app.core:Engine.run",
        "app.core:Engine._prepare",
        "app.helpers:truncate",
    }


# ---------------------------------------------------------------------------
# blast radius
# ---------------------------------------------------------------------------


def test_exact_file_path_beats_wildcard_matches(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    for name in ("pkg/fees.py", "pkg_fees.py", "fees.py", "fees%.py"):
        (tmp_path / name).write_text("def shipping(): return 7\n")
    (tmp_path / "test_quote.py").write_text("import pkg_fees\n")
    (tmp_path / "test_bill.py").write_text("import pkg.fees\n")
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        assert graph.store.match_files("fees%.py", limit=1) == ["fees%.py"]
        radius = graph.blast_radius("pkg_fees.py")
        assert radius.target == "pkg_fees.py"
        assert radius.tests == ["test_quote.py"]
        assert graph.file_summary("pkg_fees.py").path == "pkg_fees.py"
        assert graph.file_summary("fees").path == "fees.py"


def test_blast_radius_of_a_file_lists_importers(graph: Cartograph) -> None:
    radius = graph.blast_radius("src/app/helpers.py")
    assert radius.kind == "file"
    paths = {p for p, _, _ in radius.files}
    assert "src/app/core.py" in paths


def test_blast_radius_finds_the_test_file(graph: Cartograph) -> None:
    """The whole point: tell me which tests to run."""
    radius = graph.blast_radius("src/app/core.py")
    assert "tests/test_core.py" in radius.tests


@pytest.mark.parametrize(
    ("target", "depth"), [("src/app/helpers.py", 2), ("app.helpers:normalize", 3)]
)
def test_blast_limit_keeps_transitive_tests(graph: Cartograph, target: str, depth: int) -> None:
    full = graph.blast_radius(target, depth=depth)
    small = graph.blast_radius(target, depth=depth, limit=1)
    assert small.tests == full.tests == ["tests/test_core.py"]
    assert small.files == [("src/app/core.py", 1, False)]
    assert small.symbols == full.symbols[:1]
    assert small.truncated
    assert not graph.blast_radius(target, depth=depth - 1, limit=1).tests


def test_blast_limit_must_be_positive(graph: Cartograph) -> None:
    with pytest.raises(ValueError, match="limit"):
        graph.blast_radius("src/app/helpers.py", limit=0)


def test_blast_limit_respects_call_confidence_but_keeps_imports(graph: Cartograph) -> None:
    assert not graph.blast_radius("app.helpers:normalize", min_confidence=PRECISE, limit=1).tests
    by_file = graph.blast_radius("src/app/helpers.py", min_confidence=PRECISE, limit=1)
    assert by_file.tests == ["tests/test_core.py"]


def test_blast_prioritizes_nearby_tests_beyond_default_limit(tmp_path: Path) -> None:
    (tmp_path / "base.py").write_text("def fetch(): return 1\n")
    (tmp_path / "api.py").write_text("from base import fetch\ndef read(): return fetch()\n")
    (tmp_path / "test_z.py").write_text("from base import fetch\ndef test_direct(): fetch()\n")
    for i in range(61):
        (tmp_path / f"test_{i:02}.py").write_text(
            "from api import read\ndef test_a(): read()\ndef test_b(): read()\n"
        )
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        for target in ("base.py", "base:fetch"):
            radius = graph.blast_radius(target)
            assert radius.tests == ["test_z.py", *(f"test_{i:02}.py" for i in range(61))]
            assert radius.truncated


def test_file_blast_picks_a_shortest_import_even_beyond_limit(tmp_path: Path) -> None:
    (tmp_path / "base.py").write_text("import z\n")
    (tmp_path / "z.py").write_text("import base\n")
    (tmp_path / "test_direct.py").write_text("import z\nimport base\n")
    db = tmp_path / "index.db"
    index_repo(tmp_path, db_path=db)
    # The first path alphabetically is neither the first imported nor the first indexed.
    (tmp_path / "a.py").write_text("import base\n")
    (tmp_path / "test_far.py").write_text("import z\nimport a\nimport a\n")
    index_repo(tmp_path, db_path=db)
    with Cartograph.load(db) as graph:
        full = graph.blast_radius("base.py")
        assert full.files == graph.store.dependent_files("base.py")
        small = graph.blast_radius("base.py", limit=1)
        assert small.files == [("test_direct.py", 1, True)]
        assert small.test_evidence == {"test_direct.py": 1, "test_far.py": 2}
        assert small.test_imports["test_direct.py"].line == 2
        step = small.test_imports["test_far.py"]
        assert (step.target, step.line) == ("a.py", 2)
        steps = graph.store.import_steps("base.py", depth=3)
        assert small.test_imports == {p: steps[p] for p in small.tests}


def test_blast_radius_excludes_same_file_symbols(graph: Cartograph) -> None:
    radius = graph.blast_radius("src/app/helpers.py")
    assert all(n.symbol.path != "src/app/helpers.py" for n in radius.symbols), (
        "same-file callers are not impact; they move with the change"
    )


def test_blast_radius_of_a_symbol(graph: Cartograph) -> None:
    radius = graph.blast_radius("app.helpers:normalize")
    assert radius.kind == "symbol"
    assert "app.core:Engine._prepare" in names(radius.symbols)


def test_blast_radius_of_a_leaf_is_empty(graph: Cartograph) -> None:
    radius = graph.blast_radius("app.helpers:_internal_only")
    assert radius.symbols == []


def test_blast_radius_partial_path_match(graph: Cartograph) -> None:
    radius = graph.blast_radius("helpers.py")
    assert radius.target == "src/app/helpers.py"


# ---------------------------------------------------------------------------
# overviews
# ---------------------------------------------------------------------------


def test_architecture_detects_the_planted_cycle(graph: Cartograph) -> None:
    arch = graph.architecture()
    assert ["app.cycle_a", "app.cycle_b"] in arch.cycles


def test_architecture_layers_put_leaves_deepest(graph: Cartograph) -> None:
    arch = graph.architecture()
    # helpers is imported by core, which is imported by api.
    assert arch.layers["app.helpers"] > arch.layers["app.core"]


def test_entry_points_include_the_top_layer(graph: Cartograph) -> None:
    arch = graph.architecture()
    assert "app.api:handle" in {s.qualname for s in arch.entry_points}


def test_hotspots_are_rank_ordered(graph: Cartograph) -> None:
    arch = graph.architecture()
    ranks = [sym.rank for sym, _ in arch.hotspots]
    assert ranks == sorted(ranks, reverse=True)


def test_file_summary(graph: Cartograph) -> None:
    summary = graph.file_summary("src/app/core.py")
    assert summary.lang == "python"
    assert {s.name for s in summary.symbols} >= {"Engine", "run", "build_engine"}
    assert any(target == "src/app/helpers.py" for _, target, ext in summary.imports if not ext)
    assert "src/app/api.py" in summary.imported_by


def test_file_summary_marks_external_imports(graph: Cartograph) -> None:
    summary = graph.file_summary("svc/store.go")
    assert any(module == "strings" and ext for module, _, ext in summary.imports)


def test_file_summary_unknown_path_raises(graph: Cartograph) -> None:
    with pytest.raises(LookupError):
        graph.file_summary("no/such/file.py")


def test_stats_are_internally_consistent(graph: Cartograph) -> None:
    stats = graph.stats()
    assert stats["symbols"] > 0
    assert stats["resolved_sites"] <= stats["call_sites"] <= stats["edges"]
    assert 0.0 <= float(stats["internal_resolution_rate"]) <= 1.0  # type: ignore[arg-type]
    assert set(stats["by_lang"]) == {"python", "typescript", "go"}  # type: ignore[arg-type]


def test_symbol_source_returns_the_definition(graph: Cartograph) -> None:
    detail = graph.symbol_detail("app.helpers:normalize", include_source=True)
    assert detail.source is not None
    assert "def normalize" in detail.source


def test_index_not_found_is_explicit(tmp_path: Path) -> None:
    from cartograph.service import IndexNotFoundError

    with pytest.raises(IndexNotFoundError):
        Cartograph.load(tmp_path / "nope.db")


def test_suggestion_evidence_uses_one_reachable_call_site(tmp_path: Path) -> None:
    (tmp_path / "base.py").write_text("class Repo:\n    def fetch(self): return 1\n")
    (tmp_path / "test_api.py").write_text(
        "from base import Repo\n"
        "def test_a(obj): obj.fetch()\n"
        "def test_b(obj: Repo): obj.fetch()\n"
        "def test_c(obj: Repo): obj.fetch()\n"
    )
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        target = graph.find_symbol("base:Repo.fetch")[0]
        radius = graph.blast_radius("base:Repo.fetch", limit=1)
        assert radius.tests == graph.store.caller_tests(target, depth=3, min_confidence=BROAD)
        assert radius.tests == ["test_api.py"]
        site = radius.test_evidence["test_api.py"]
        assert not isinstance(site, int)
        assert site.caller == "test_api:test_b"
        assert (site.line, site.reason) == (3, "inferred-type")
        assert (site.confidence, site.depth) == (0.97, 1)


def test_traversal_keeps_evidence_from_one_route(tmp_path: Path) -> None:
    (tmp_path / "base.py").write_text("class Repo:\n    def fetch(self): return 1\n")
    (tmp_path / "api.py").write_text(
        "from base import Repo\ndef route(obj: Repo): return obj.fetch()\n"
    )
    (tmp_path / "test_api.py").write_text(
        "from api import route\ndef test_both(obj):\n    route(obj)\n    obj.fetch()\n"
    )
    indexed = index_repo(tmp_path, db_path=tmp_path / "index.db")
    with Cartograph.load(indexed.db_path) as graph:
        target = "base:Repo.fetch"
        caller = "test_api:test_both"
        radius = graph.blast_radius(target)
        site = radius.test_evidence["test_api.py"]
        assert not isinstance(site, int)
        direct = next(n for n in radius.symbols if n.symbol.qualname == caller)
        _, callees = graph.calls(caller, min_confidence=BROAD)
        callee = next(n for n in callees if n.symbol.qualname == target)
        expected = (1, 4, "name-only", 0.45)
        assert (site.depth, site.line, site.reason, site.confidence) == expected
        for hit in (direct, callee):
            assert (hit.depth, hit.via_line, hit.reason, hit.confidence) == expected

        # Filtering out the weak direct call leaves the stronger two-hop route.
        _, callers = graph.who_calls(target, min_confidence=PRECISE)
        via = next(n for n in callers if n.symbol.qualname == caller)
        assert (via.depth, via.via_line, via.reason, via.confidence) == (2, 3, "import", 0.9)
