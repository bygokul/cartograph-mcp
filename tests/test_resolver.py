"""Resolution rules: each one must fire, and none may over-claim.

These tests pin the *confidence contract*, not just connectivity. The whole
design rests on callers being able to trust that >=0.5 means "structurally
justified" and <0.5 means "name match only", so a rule silently getting promoted
is a correctness bug even though nothing crashes.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from cartograph.graph.resolver import AMBIGUOUS_CEILING, CONFIDENCE
from cartograph.graph.store import GraphStore
from cartograph.indexer.pipeline import index_repo
from cartograph.service import Cartograph


def edges_of(db: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    rows = list(
        conn.execute(
            "SELECT s.qualname AS src, d.qualname AS dst, e.dst_name, e.kind, "
            "e.reason, e.confidence FROM edges e "
            "JOIN symbols s ON s.id = e.src_id "
            "LEFT JOIN symbols d ON d.id = e.dst_id"
        )
    )
    conn.close()
    return rows


def build(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    for rel, body in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    db = tmp_path / "graph.db"
    index_repo(repo, db_path=db)
    return db


def find(rows: list[sqlite3.Row], src_tail: str, dst_name: str) -> sqlite3.Row:
    for row in rows:
        if row["src"].endswith(src_tail) and row["dst_name"] == dst_name:
            return row
    raise AssertionError(
        f"no edge {src_tail} -> {dst_name}; have: "
        + ", ".join(f"{r['src']}->{r['dst_name']}({r['reason']})" for r in rows)
    )


# ---------------------------------------------------------------------------
# individual rules
# ---------------------------------------------------------------------------


def test_same_file_rule(tmp_path: Path) -> None:
    db = build(tmp_path, {"m.py": "def helper():\n    pass\n\ndef caller():\n    helper()\n"})
    edge = find(edges_of(db), "caller", "helper")
    assert edge["reason"] == "same-file"
    assert edge["confidence"] == CONFIDENCE["same-file"]
    assert edge["dst"].endswith("helper")


def test_import_rule_beats_bare_name(tmp_path: Path) -> None:
    """An explicit import must win over an identically named symbol elsewhere."""
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/target.py": "def work():\n    pass\n",
            "pkg/decoy.py": "def work():\n    pass\n",
            "pkg/user.py": "from pkg.target import work\n\ndef go():\n    work()\n",
        },
    )
    edge = find(edges_of(db), "go", "work")
    assert edge["reason"] == "import"
    assert edge["confidence"] == CONFIDENCE["import"]
    assert edge["dst"] == "pkg.target:work"


def test_class_calls_with_builtin_names_require_a_known_owner(tmp_path: Path) -> None:
    store = "class Store:\n    @classmethod\n    def open(cls, path): pass\n"
    db = build(
        tmp_path,
        {
            "store.py": store,
            "decoy.py": store,
            "caller.py": (
                "from store import Store as Reader\n"
                "from pathlib import Path\n"
                "class Local:\n"
                "    @staticmethod\n"
                "    def open(path): pass\n"
                "def go(p):\n"
                "    Reader . open(p)\n"
                "    Local.open(p)\n"
                "    open(p)\n"
                "    p.open()\n"
                "    Path.open(p)\n"
                "    Missing.open(p)\n"
                "    pkg.Local.open(p)\n"
                "    Nested.open(p)\n"
                "class Outer:\n"
                "    class Nested:\n"
                "        def open(self): pass\n"
            ),
        },
    )
    rows = edges_of(db)
    assert sorted((r["dst_name"], r["dst"]) for r in rows) == [
        ("Local.open", "caller:Local.open"),
        ("Reader.open", "store:Store.open"),
    ]
    for row in rows:
        assert row["reason"] == "receiver-type"
        assert row["confidence"] == CONFIDENCE["receiver-type"]

    repo = tmp_path / "repo"
    warm = index_repo(repo, db_path=db).stats
    assert warm.files_indexed == 0
    assert warm.edges == warm.call_sites == warm.resolved_sites == 2
    (repo / "store.py").write_text(store.replace("open", "load"), encoding="utf-8")
    assert index_repo(repo, db_path=db).stats.call_sites == 1
    assert [r["dst"] for r in edges_of(db)] == ["caller:Local.open"]


@pytest.mark.parametrize(
    "caller",
    [
        "def go(Store): Store.open()",
        "def go(Store: object): Store.open()",
        "def go(Store=None): Store.open()",
        "def go(Store: object = None): Store.open()",
        "def go(p):\n    try: pass\n    except ValueError as Store: Store.open()",
        "def go(p):\n    with p as (Store, _): Store.open()",
        "def go(p):\n    with p as [_, [Store]]: Store.open()",
        "def go(p):\n    match p:\n        case X() as Store: Store.open()",
        "def go(p):\n    match p:\n        case X(k=Store): Store.open()",
        "def go(p):\n    match p:\n        case [*Store]: Store.open()",
        "def go(p):\n    match p:\n        case {**Store}: Store.open()",
        "from b import *\ndef go(): Store.open()",
        "def go(*Store): Store.open()",
        "def go(**Store): Store.open()",
        "def go(xs):\n    for _, Store in xs: Store.open()",
        "def go(xs): (Store, _) = xs; Store.open()",
        "def go(xs): [Store, _] = xs; Store.open()",
        "def go(): return lambda Store: Store.open()",
        "def go(p):\n    if (Store := p): Store.open()",
        "def go(p):\n    match p:\n        case Store: Store.open()",
        "def go(xs): [Store.open() for Store in xs]",
        "def go(xs):\n    for Store in xs: Store.open()",
        "def go(p):\n    with p as Store: Store.open()",
        "def go(p): Store = p; Store.open()",
        "def go(p): Store += p; Store.open()",
        "def go(p): Store.open(p)\nclass Store: pass",
        "def go(p): Store.open(p)\nfrom b import Store",
        "def go(p): Store(p).open()",
        "Store.open()",
    ],
)
def test_unproven_or_unowned_builtin_calls_are_ignored(tmp_path: Path, caller: str) -> None:
    store = "class Store:\n    def open(self): pass\n"
    db = build(
        tmp_path,
        {"a.py": store, "b.py": store, "user.py": f"from a import Store\n{caller}\n"},
    )
    assert not any(row["dst_name"].endswith(".open") for row in edges_of(db))
    assert (
        index_repo(tmp_path / "repo", db_path=db, force=True).resolution.module_level_dropped == 0
    )


@pytest.mark.parametrize("package", ["pkg", "Store"])
def test_submodule_is_not_its_same_named_class(tmp_path: Path, package: str) -> None:
    db = build(
        tmp_path,
        {
            f"{package}/__init__.py": "",
            f"{package}/Store.py": (
                "def open(): pass\nclass Store:\n    @staticmethod\n    def open(): pass\n"
            ),
            "caller.py": f"from {package} import Store\ndef run(): Store.open()\n",
            "direct.py": (
                f"from {package}.Store import Store\ndef run(): Store.flag = 1; Store.open()\n"
            ),
            "other/__init__.py": "",
            "other/user.py": "from .Store import Store\ndef run(): Store.open()\n",
            "other/Store/__init__.py": "",
            "other/Store/Store.py": "class Store:\n    def open(self): pass\n",
            "other/caller.py": "from .local import Store\ndef run(p): Store.open(p)\n",
            "other/local.py": "class Store:\n    def open(self): pass\n",
        },
    )
    assert sorted((r["src"], r["dst"]) for r in edges_of(db)) == [
        ("direct:run", f"{package}.Store:Store.open"),
        ("other.caller:run", "other.local:Store.open"),
    ]


def test_imported_class_with_a_competing_binding_is_ignored(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "store.py": "class Store:\n    def open(self): pass\nfrom elsewhere import Store\n",
            "caller.py": "from store import Store\ndef go(p): Store.open(p)\n",
        },
    )
    assert edges_of(db) == []


def test_receiver_type_rule(tmp_path: Path) -> None:
    """`Klass.method()` where Klass is a known container resolves to the method."""
    db = build(
        tmp_path,
        {
            "m.py": (
                "class Klass:\n"
                "    def method(self):\n"
                "        pass\n"
                "\n"
                "class Other:\n"
                "    def method(self):\n"
                "        pass\n"
                "\n"
                "def go(k):\n"
                "    Klass.method(k)\n"
            )
        },
    )
    edge = find(edges_of(db), "go", "Klass.method")
    assert edge["dst"] == "m:Klass.method"
    assert edge["confidence"] >= 0.5


def test_self_call_stays_in_its_class(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "m.py": (
                "class A:\n"
                "    def run(self):\n"
                "        return self.step()\n"
                "    def step(self):\n"
                "        return 1\n"
                "\n"
                "class B:\n"
                "    def step(self):\n"
                "        return 2\n"
            )
        },
    )
    edge = find(edges_of(db), "A.run", "self.step")
    assert edge["dst"] == "m:A.step", "self.step() must not leak into class B"


def test_same_named_python_classes_keep_direct_receivers_local(tmp_path: Path) -> None:
    # Eight distinct Worker definitions; only the two target method names repeat.
    # The shortest and the alphabetically earliest module names are decoys.
    modules = ["b", "cc", "dd", "ee", "ff", "gg", "hh", "longer"]
    files = {}
    for i, module in enumerate(modules):
        files[f"{module}.py"] = (
            "class Worker:\n"
            f"    def run_{i}(self): return self.step() + self.class_run_{i}()\n"
            f"    def step(self): return {i}\n"
            "    @classmethod\n"
            f"    def class_run_{i}(cls): return cls.class_step()\n"
            "    @classmethod\n"
            f"    def class_step(cls): return {i}\n"
            f"def entry_{i}(): return Worker.run_{i}(Worker())\n"
        )
        files[f"tests/test_worker_{i}.py"] = (
            f"from {module} import entry_{i}\n"
            f"def test_worker_{i}(): assert entry_{i}() == {2 * i}\n"
        )
    db = build(tmp_path, files)
    repo = tmp_path / "repo"

    def check_mapping() -> None:
        rows = edges_of(db)
        for i, module in enumerate(modules):
            for source, receiver, target in (
                (f"run_{i}", "self", "step"),
                (f"class_run_{i}", "cls", "class_step"),
            ):
                edge = find(rows, f"{module}:Worker.{source}", f"{receiver}.{target}")
                assert edge["dst"] == f"{module}:Worker.{target}"
                assert edge["reason"] == "receiver-type"
                assert edge["confidence"] == CONFIDENCE["receiver-type"]
            # The test -> entry -> run -> step call path crosses file boundaries.
            with Cartograph.load(db) as graph:
                radius = graph.blast_radius(f"{module}:Worker.step")
                assert radius.tests == [f"tests/test_worker_{i}.py"]
                evidence = radius.test_evidence[radius.tests[0]]
                assert not isinstance(evidence, int)
                assert evidence.depth == 3

    check_mapping()

    # A new shorter/earlier namesake cannot redirect calls in untouched files.
    added = repo / "a.py"
    added.write_text(
        "class Worker:\n    def step(self): pass\n    def class_step(cls): pass\n", encoding="utf-8"
    )
    index_repo(repo, db_path=db)
    check_mapping()
    added.unlink()
    index_repo(repo, db_path=db)
    check_mapping()


@pytest.mark.parametrize(
    ("body", "src", "call", "duplicate"),
    [
        # Multiple exact owner/target/source rows must not be deduplicated by kind.
        (
            "class Worker:\n    def run(self): self.step()\n"
            "    def step(self): pass\nclass Worker: pass\n",
            "Worker.run",
            "self.step",
            ("Worker", 2),
        ),
        (
            "class Worker:\n    def run(self): self.step()\n"
            "    def step(self): pass\ndef Worker(): pass\n",
            "Worker.run",
            "self.step",
            ("Worker", 2),
        ),
        (
            "class Worker:\n    def run(self): self.step()\n"
            "    def run(self): pass\n    def step(self): pass\n",
            "Worker.run",
            "self.step",
            ("Worker.run", 2),
        ),
        (
            "class Worker:\n    def run(self): self.step()\n"
            "    @property\n    def step(self): pass\n"
            "    @step.setter\n    def step(self, value): pass\n",
            "Worker.run",
            "self.step",
            ("Worker.step", 2),
        ),
        (
            "from typing import overload\nclass Worker:\n    def run(self): self.step()\n"
            "    @overload\n    def step(self, value: int): ...\n"
            "    @overload\n    def step(self, value: str): ...\n"
            "    def step(self, value): pass\n",
            "Worker.run",
            "self.step",
            ("Worker.step", 3),
        ),
        # Only the literal bare receiver qualifies, not an attribute ending in self.
        (
            "class Worker:\n    def run(self, node): node.self.step()\n    def step(self): pass\n",
            "Worker.run",
            "node.self.step",
            None,
        ),
        # Even when inferred type search falls through, do not change the fallback.
        (
            "class Other: pass\nclass Worker:\n    def run(self: Other): self.step()\n"
            "    def step(self): pass\n",
            "Worker.run",
            "self.step",
            None,
        ),
        # Same-named owner with no direct target retains existing lookup behavior.
        (
            "class Base:\n    def step(self): pass\n"
            "class Worker(Base):\n    def run(self): self.step()\n",
            "Worker.run",
            "self.step",
            None,
        ),
    ],
)
def test_ineligible_self_receiver_keeps_existing_pick(
    tmp_path: Path, body: str, src: str, call: str, duplicate: tuple[str, int] | None
) -> None:
    db = build(
        tmp_path,
        {
            "a.py": "class Worker:\n    def step(self): pass\n",
            "bb.py": "class Worker:\n    def step(self): pass\n",
            "longer.py": body,
        },
    )
    if duplicate is not None:
        local, count = duplicate
        conn = sqlite3.connect(db)
        (observed,) = conn.execute(
            "SELECT COUNT(*) FROM symbols WHERE qualname = ?", (f"longer:{local}",)
        ).fetchone()
        conn.close()
        assert observed == count
    edge = find(edges_of(db), f"longer:{src}", call)
    assert edge["reason"] == "receiver-type"
    assert edge["confidence"] == CONFIDENCE["receiver-type"]
    assert edge["dst"] == "a:Worker.step"


def test_literal_self_receiver_other_scopes_and_languages(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "a.py": "class Worker:\n    def step(self): pass\n",
            "longer.py": (
                "class Worker:\n"
                "    def step(self): pass\n"
                "    def run(self):\n"
                "        def inner(): self.step()\n"
                "    def make(self): return lambda: self.step()\n"
                "    def subtype(self):\n"
                "        class Inner(self.step): pass\n"
                "class Outer:\n"
                "    class Worker:\n"
                "        def step(self): pass\n"
                "        def run(self): self.step()\n"
            ),
            "typed_longer.ts": (
                "class Worker { step() {} run() { const self = this; self.step(); } }"
            ),
            "js_longer.js": (
                "class Worker { step() {} run() { const self = this; self.step(); } }"
            ),
        },
    )
    rows = edges_of(db)
    # Captured function has its own indexed scope. Lambdas do not.
    for source, kind in (
        ("Worker.run.inner", "calls"),
        ("Outer.Worker.run", "calls"),
        ("Worker.subtype.Inner", "inherits"),
    ):
        assert sorted(
            (r["dst"], r["reason"], r["kind"])
            for r in rows
            if r["src"] == f"longer:{source}" and r["dst_name"] == "self.step"
        ) == [
            ("longer:Outer.Worker.step", "ambiguous", kind),
            ("longer:Worker.step", "ambiguous", kind),
        ]
    lambda_call = find(rows, "longer:Worker.make", "self.step")
    assert lambda_call["dst"] == "longer:Worker.step"
    assert lambda_call["reason"] == "receiver-type"
    # The JS/TS aliases participate in the existing heuristic, not Python's tie-break.
    for module in ("typed_longer", "js_longer"):
        edge = find(rows, f"{module}:Worker.run", "self.step")
        assert edge["dst"] == "a:Worker.step"
        assert edge["reason"] == "receiver-type"


def test_self_receiver_lexical_recursion_and_base_override(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "a.py": "class Worker:\n    def step(self): pass\n",
            "longer.py": (
                "class Worker:\n"
                "    def step(self): return self.step()\n"
                "    def run(self): return self.step()\n"
                "class Child(Worker):\n"
                "    def step(self): return 1\n"
            ),
        },
    )
    rows = edges_of(db)
    for source in ("step", "run"):
        edge = find(rows, f"longer:Worker.{source}", "self.step")
        assert edge["dst"] == "longer:Worker.step"
        assert edge["reason"] == "receiver-type"
    # These are lexical suggestions; (Child()).run() can reach its override.


def test_same_module_rule(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "def shared():\n    pass\n",
            "pkg/b.py": "def go():\n    shared()\n",
            "other/__init__.py": "",
            "other/c.py": "def shared():\n    pass\n",
        },
    )
    edge = find(edges_of(db), "go", "shared")
    # Same package beats the identically named symbol in `other`.
    assert edge["reason"] in ("same-module", "ambiguous")
    if edge["reason"] == "same-module":
        assert edge["dst"] == "pkg.a:shared"


def test_unique_global_only_for_bare_calls(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "def only_one():\n    pass\n",
            "pkg/b.py": "def go():\n    only_one()\n",
        },
    )
    edge = find(edges_of(db), "go", "only_one")
    assert edge["reason"] in ("unique-global", "same-module", "import")
    assert edge["confidence"] >= 0.5


def test_untyped_receiver_is_demoted_below_precision_threshold(tmp_path: Path) -> None:
    """The bug this rule exists for: `seen.add()` must not become `Budget.add()`.

    A method name that happens to be unique in the repo is *not* evidence when
    the receiver is a local of unknown type -- here `bag` is a builtin `set`.
    """
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/budget.py": "class Budget:\n    def consume(self, n):\n        pass\n",
            "pkg/user.py": "def go(items):\n    bag = {}\n    bag.consume(1)\n",
        },
    )
    edge = find(edges_of(db), "go", "bag.consume")
    assert edge["reason"] == "name-only"
    assert edge["confidence"] < 0.5, "an untyped receiver must stay below the precision line"


def test_external_is_distinguished_from_unresolved(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "m.py": (
                "import json\n"
                "from collections import defaultdict\n"
                "\n"
                "def go(raw):\n"
                "    json.loads(raw)\n"
                "    defaultdict(list)\n"
                "    mystery.thing()\n"
            )
        },
    )
    rows = edges_of(db)
    assert find(rows, "go", "json.loads")["reason"] == "external"
    assert find(rows, "go", "defaultdict")["reason"] == "external"
    assert find(rows, "go", "mystery.thing")["reason"] == "unresolved"


def test_ambiguous_keeps_several_low_confidence_candidates(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "a/__init__.py": "",
            "a/one.py": "def dup():\n    pass\n",
            "b/__init__.py": "",
            "b/two.py": "def dup():\n    pass\n",
            "c/__init__.py": "",
            "c/three.py": "def dup():\n    pass\n",
            "caller.py": "def go():\n    dup()\n",
        },
    )
    rows = [r for r in edges_of(db) if r["dst_name"] == "dup" and r["src"].endswith("go")]
    assert len(rows) > 1, "ambiguity should be preserved, not silently collapsed"
    assert all(r["reason"] == "ambiguous" for r in rows)
    assert all(r["confidence"] <= AMBIGUOUS_CEILING for r in rows)


def test_inherits_prefers_type_like_symbols(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "m.py": (
                "class Base:\n    pass\n\n"
                "def Base_helper():\n    pass\n\n"
                "class Child(Base):\n    pass\n"
            )
        },
    )
    edge = find([r for r in edges_of(db) if r["kind"] == "inherits"], "Child", "Base")
    assert edge["dst"] == "m:Base"


def test_instantiates_edge(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {"m.py": "class Thing:\n    pass\n\ndef make():\n    return Thing()\n"},
    )
    edge = find(edges_of(db), "make", "Thing")
    assert edge["dst"] == "m:Thing"


# ---------------------------------------------------------------------------
# cross-language
# ---------------------------------------------------------------------------


def test_typescript_relative_import_resolves(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "web/util.ts": "export function helper(): void {}\n",
            "web/main.ts": (
                "import { helper } from './util';\nexport function go(): void { helper(); }\n"
            ),
        },
    )
    edge = find(edges_of(db), "go", "helper")
    assert edge["reason"] == "import"
    assert edge["dst"] == "web/util:helper"


def test_typescript_index_import_resolves(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "web/lib/index.ts": "export function core(): void {}\n",
            "web/main.ts": "import { core } from './lib';\nexport function go() { core(); }\n",
        },
    )
    edge = find(edges_of(db), "go", "core")
    assert edge["dst"] == "web/lib:core"


def test_go_same_package_resolves(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "svc/a.go": 'package svc\n\nfunc Helper() string { return "" }\n',
            "svc/b.go": "package svc\n\nfunc Go() string { return Helper() }\n",
        },
    )
    edge = find(edges_of(db), "Go", "Helper")
    assert edge["reason"] == "same-module"
    assert edge["confidence"] == CONFIDENCE["same-module"]


# ---------------------------------------------------------------------------
# invariants
# ---------------------------------------------------------------------------


def test_every_reason_is_a_known_rule(tmp_path: Path) -> None:
    db = build(tmp_path, {"m.py": "def a():\n    b()\n\ndef b():\n    pass\n"})
    known = set(CONFIDENCE) | {"ambiguous"}
    for row in edges_of(db):
        assert row["reason"] in known, f"unknown resolution reason {row['reason']!r}"


def test_resolved_edges_never_have_zero_confidence(tmp_path: Path) -> None:
    db = build(tmp_path, {"m.py": "def a():\n    b()\n\ndef b():\n    pass\n"})
    for row in edges_of(db):
        if row["dst"] is not None:
            assert row["confidence"] > 0.0
        else:
            assert row["confidence"] == 0.0


def test_resolution_is_deterministic(tmp_path: Path) -> None:
    """Two indexes of identical trees must produce identical graphs.

    Non-determinism here would make the CI gate flap, so the tie-breaks in
    `_pick` are load-bearing.
    """
    files = {
        "pkg/__init__.py": "",
        "pkg/a.py": "def dup():\n    pass\n",
        "pkg/b.py": "def dup():\n    pass\n",
        "pkg/c.py": "def go():\n    dup()\n",
    }
    first = build(tmp_path / "one", files)
    second = build(tmp_path / "two", files)

    def signature(db: Path) -> list[tuple[str, str, str, float]]:
        return sorted((r["src"], r["dst_name"], r["reason"], r["confidence"]) for r in edges_of(db))

    assert signature(first) == signature(second)


def test_deleting_a_target_removes_its_edges(tmp_path: Path) -> None:
    """Resolution is global on every run, so edges cannot outlive their target."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "target.py").write_text("def work():\n    pass\n")
    (repo / "pkg" / "user.py").write_text("from pkg.target import work\n\ndef go():\n    work()\n")
    db = tmp_path / "g.db"
    index_repo(repo, db_path=db)
    assert any(r["dst_name"] == "work" and r["dst"] for r in edges_of(db))

    (repo / "pkg" / "target.py").unlink()
    index_repo(repo, db_path=db)

    with GraphStore.open(db, create=False) as store:
        assert store.find_symbols("work", exact=True) == []
    dangling = [r for r in edges_of(db) if r["dst_name"] == "work" and r["dst"] is not None]
    assert dangling == [], "an edge survived the deletion of its target"


@pytest.mark.parametrize("rule", ["same-file", "import", "receiver-type", "same-module"])
def test_precision_rules_are_above_the_threshold(rule: str) -> None:
    from cartograph.service import PRECISE

    assert CONFIDENCE[rule] >= PRECISE


def test_name_only_is_below_the_threshold() -> None:
    from cartograph.service import BROAD, PRECISE

    assert BROAD <= CONFIDENCE["name-only"] < PRECISE


# ---------------------------------------------------------------------------
# local type inference (v0.2)
# ---------------------------------------------------------------------------


def test_inferred_receiver_beats_a_name_collision(tmp_path: Path) -> None:
    """The payoff: knowing the receiver's *type* beats matching a method name.

    Two classes both define `run`. Without inference this is `ambiguous` at best
    and wrong at worst; with it, the edge is exact.
    """
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/engine.py": "class Engine:\n    def run(self):\n        pass\n",
            "pkg/other.py": "class Other:\n    def run(self):\n        pass\n",
            "pkg/user.py": (
                "from pkg.engine import Engine\n\n"
                "def go():\n"
                "    engine = Engine()\n"
                "    engine.run()\n"
            ),
        },
    )
    edge = find(edges_of(db), "go", "engine.run")
    assert edge["reason"] == "inferred-type"
    assert edge["dst"] == "pkg.engine:Engine.run"
    assert edge["confidence"] == CONFIDENCE["inferred-type"]


def test_inference_resolves_a_self_attribute_across_methods(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/engine.py": "class Engine:\n    def start(self):\n        pass\n",
            "pkg/store.py": (
                "from pkg.engine import Engine\n\n"
                "class Store:\n"
                "    def __init__(self):\n"
                "        self.engine = Engine()\n\n"
                "    def run(self):\n"
                "        self.engine.start()\n"
            ),
        },
    )
    edge = find(edges_of(db), "Store.run", "self.engine.start")
    assert edge["reason"] == "inferred-type"
    assert edge["dst"] == "pkg.engine:Engine.start"


def test_inferred_third_party_receiver_is_external_not_unresolved(tmp_path: Path) -> None:
    """ "It's stdlib" is a real answer; "no idea" is not.

    Before inference, every `self.conn.execute` landed in `unresolved`, which on
    a real repo is the single largest bucket and says nothing.
    """
    db = build(
        tmp_path,
        {
            "m.py": (
                "import sqlite3\n\n"
                "class Store:\n"
                "    def __init__(self, conn: sqlite3.Connection):\n"
                "        self.conn = conn\n\n"
                "    def run(self):\n"
                "        self.conn.execute('select 1')\n"
            )
        },
    )
    assert find(edges_of(db), "Store.run", "self.conn.execute")["reason"] == "external"


@pytest.mark.parametrize(
    ("imports", "annotation"),
    [
        ("import sqlite3", "sqlite3.Connection"),
        ("import sqlite3 as sql", "sql.Connection"),
        ("from sqlite3 import Connection", "Connection"),
        ("from sqlite3 import Connection as Conn", "Conn"),
        ("import vendor.db as vendor_db", "vendor_db.Connection"),
    ],
)
def test_external_python_type_does_not_match_repository_decoy(
    tmp_path: Path, imports: str, annotation: str
) -> None:
    decoy = annotation.rsplit(".", 1)[-1]
    db = build(
        tmp_path,
        {
            "local.py": f"class {decoy}:\n    def execute(self): pass\n",
            "caller.py": f"{imports}\n\ndef go(conn: {annotation}):\n    conn.execute()\n",
        },
    )
    edge = find(edges_of(db), "go", "conn.execute")
    assert (edge["dst"], edge["reason"], edge["confidence"]) == (None, "external", 0.0)


def test_external_receiver_in_same_named_wrapper_is_not_a_self_call(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "wrapper.py": (
                "import sqlite3\n\nclass Connection:\n"
                "    def __init__(self, raw: sqlite3.Connection):\n"
                "        self.raw = raw\n"
                "    def execute(self):\n        self.raw.execute()\n"
            )
        },
    )
    edge = find(edges_of(db), "Connection.execute", "self.raw.execute")
    assert (edge["dst"], edge["reason"], edge["confidence"]) == (None, "external", 0.0)


@pytest.mark.parametrize(
    "imports",
    [
        "from Connection import unrelated",
        "import Connection as unrelated",
        "from sqlite3 import Connection\nfrom local import Connection",
        "from local import Connection\nfrom sqlite3 import Connection",
        "from .missing import Connection",
        "from sqlite3 import Connection\nfrom .missing import Connection",
        "from .missing import Connection\nfrom sqlite3 import Connection",
    ],
)
def test_uncertain_external_python_type_keeps_existing_member_heuristic(
    tmp_path: Path, imports: str
) -> None:
    db = build(
        tmp_path,
        {
            "local.py": "class Connection:\n    def execute(self): pass\n",
            "caller.py": f"{imports}\n\ndef go(conn: Connection):\n    conn.execute()\n",
        },
    )
    edge = find(edges_of(db), "go", "conn.execute")
    assert edge["dst"] == "local:Connection.execute"
    assert edge["reason"] == "inferred-type"


def test_external_import_shadowed_by_local_class_is_not_forced_external(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "caller.py": (
                "from sqlite3 import Connection\n\nclass Connection:\n"
                "    def execute(self): pass\n\ndef go(conn: Connection):\n    conn.execute()\n"
            )
        },
    )
    edge = find(edges_of(db), "go", "conn.execute")
    assert edge["dst"] == "caller:Connection.execute"
    assert edge["reason"] == "inferred-type"


def test_dotted_import_tail_does_not_prove_python_binding(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "local.py": "class Connection:\n    def execute(self): pass\n",
            "caller.py": (
                "import vendor.Connection\n\ndef outer(Connection):\n"
                "    def go(conn: Connection):\n        conn.execute()\n"
            ),
        },
    )
    edge = find(edges_of(db), "go", "conn.execute")
    assert edge["dst"] == "local:Connection.execute"
    assert edge["reason"] == "inferred-type"


@pytest.mark.parametrize(
    "imports",
    ["import sqlite3 as pkg\nimport pkg.internal", "import pkg.internal\nimport sqlite3 as pkg"],
)
def test_dotted_module_may_replace_external_alias(tmp_path: Path, imports: str) -> None:
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/internal.py": "class Connection:\n    def execute(self): pass\n",
            "caller.py": (
                f"{imports}\n\ndef go(conn: pkg.internal.Connection):\n    conn.execute()\n"
            ),
        },
    )
    edge = find(edges_of(db), "go", "conn.execute")
    assert edge["dst"] == "pkg.internal:Connection.execute"
    assert edge["reason"] == "inferred-type"


def test_wildcard_import_may_shadow_external_python_binding(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "local.py": "class Connection:\n    def execute(self): pass\n",
            "caller.py": (
                "from sqlite3 import Connection\nfrom local import *\n"
                "\ndef go(conn: Connection):\n    conn.execute()\n"
            ),
        },
    )
    edge = find(edges_of(db), "go", "conn.execute")
    assert edge["dst"] == "local:Connection.execute"
    assert edge["reason"] == "inferred-type"


def test_external_python_binding_rule_does_not_change_go_inference(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "local.go": "package p\ntype Connection struct{}\nfunc (c *Connection) Execute() {}\n",
            "caller.go": (
                'package p\nimport "vendor/db"\nfunc goer(c *db.Connection) { c.Execute() }\n'
            ),
        },
    )
    edge = find(edges_of(db), "goer", "c.Execute")
    assert edge["dst"] == ".:Connection.Execute"
    assert edge["reason"] == "inferred-type"


def test_an_untyped_receiver_is_still_refused(tmp_path: Path) -> None:
    """Inference must not lower the bar for calls it could not type."""
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/budget.py": "class Budget:\n    def consume(self, n):\n        pass\n",
            "pkg/user.py": "def go(items):\n    bag = {}\n    bag.consume(1)\n",
        },
    )
    edge = find(edges_of(db), "go", "bag.consume")
    assert edge["reason"] == "name-only"
    assert edge["confidence"] < 0.5


def test_inference_never_invents_a_target(tmp_path: Path) -> None:
    """An inferred type with no such member falls through, it does not fabricate."""
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/engine.py": "class Engine:\n    def start(self):\n        pass\n",
            "pkg/user.py": (
                "from pkg.engine import Engine\n\n"
                "def go():\n"
                "    engine = Engine()\n"
                "    engine.no_such_method()\n"
            ),
        },
    )
    edge = find(edges_of(db), "go", "engine.no_such_method")
    assert edge["dst"] is None
    assert edge["reason"] in ("unresolved", "external")


def test_inferred_type_outranks_every_other_rule() -> None:
    """It is the strongest signal available without a type checker."""
    assert CONFIDENCE["inferred-type"] > CONFIDENCE["same-file"]
    assert CONFIDENCE["inferred-type"] > CONFIDENCE["import"]


# ---------------------------------------------------------------------------
# what "resolved" is allowed to mean
# ---------------------------------------------------------------------------


def test_locality_does_not_break_a_tie_it_cannot_see(tmp_path: Path) -> None:
    """Two types in one package both define `Get`; the receiver is untyped.

    Being in the same package says where the name lives, not whose method it is.
    Picking one anyway is how gin got 435 confident, arbitrary, mostly wrong
    edges -- so this must come back ambiguous instead.
    """
    db = build(
        tmp_path,
        {
            "svc/a.go": (
                "package svc\n\n"
                "type Store struct{}\n"
                "func (s *Store) Get() {}\n"
                "type Cache struct{}\n"
                "func (c *Cache) Get() {}\n"
            ),
            "svc/b.go": "package svc\n\nfunc use(x Unknown) {\n\tx.Get()\n}\n",
        },
    )
    rows = [r for r in edges_of(db) if r["dst_name"] == "x.Get"]
    assert rows, "the call site must still be recorded"
    assert all(r["reason"] == "ambiguous" for r in rows)
    assert {r["dst"] for r in rows} == {"svc:Store.Get", "svc:Cache.Get"}


def test_a_named_receiver_still_wins_over_locality(tmp_path: Path) -> None:
    """The guard must not cost us the cases where the owner *is* known."""
    db = build(
        tmp_path,
        {
            "svc/a.go": (
                "package svc\n\n"
                "type Store struct{}\n"
                "func (s *Store) Get() {}\n"
                "type Cache struct{}\n"
                "func (c *Cache) Get() {}\n"
            ),
            "svc/b.go": "package svc\n\nfunc use(s *Store) {\n\ts.Get()\n}\n",
        },
    )
    edge = find(edges_of(db), "use", "s.Get")
    assert edge["reason"] == "inferred-type"
    assert edge["dst"] == "svc:Store.Get"


def test_resolution_is_counted_per_call_site_not_per_edge(tmp_path: Path) -> None:
    """An ambiguous site must not score as N successes.

    Counting edges made the headline rate go *up* the less the resolver knew,
    because each extra guess added another "resolved" edge.
    """
    from cartograph.indexer.pipeline import index_repo

    repo = tmp_path / "repo"
    for rel, body in {
        "a/__init__.py": "",
        "a/one.py": "def dup():\n    pass\n",
        "b/__init__.py": "",
        "b/two.py": "def dup():\n    pass\n",
        "c/__init__.py": "",
        "c/three.py": "def dup():\n    pass\n",
        "caller.py": "def go():\n    dup()\n",
    }.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    stats = index_repo(repo, db_path=tmp_path / "g.db").stats

    assert stats.call_sites == 1, "one call, however many candidates it has"
    assert stats.edges == 3, "the candidates are all kept"
    assert stats.resolved_sites == 0, "three guesses are not an answer"
    assert stats.resolution_rate == 0.0


# ---------------------------------------------------------------------------
# inheritance
# ---------------------------------------------------------------------------


def test_self_call_finds_a_method_on_the_base_class(tmp_path: Path) -> None:
    """The commonest shape in class-heavy Python, and it used to be a name match.

    The `inherits` edges needed to answer it properly were already in the graph.
    """
    db = build(
        tmp_path,
        {
            "m.py": (
                "class Base:\n"
                "    def helper(self):\n"
                "        pass\n"
                "\n"
                "class Child(Base):\n"
                "    def run(self):\n"
                "        self.helper()\n"
            )
        },
    )
    edge = find(edges_of(db), "Child.run", "self.helper")
    assert edge["reason"] == "inherited"
    assert edge["dst"] == "m:Base.helper"


def test_a_direct_definition_beats_the_inherited_one(tmp_path: Path) -> None:
    """Overriding must win, or every override would report the wrong body."""
    db = build(
        tmp_path,
        {
            "m.py": (
                "class Base:\n"
                "    def helper(self):\n"
                "        pass\n"
                "\n"
                "class Child(Base):\n"
                "    def helper(self):\n"
                "        pass\n"
                "    def run(self):\n"
                "        self.helper()\n"
            )
        },
    )
    edge = find(edges_of(db), "Child.run", "self.helper")
    assert edge["reason"] == "receiver-type"
    assert edge["dst"] == "m:Child.helper"


def test_inheritance_is_walked_transitively(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "m.py": (
                "class A:\n"
                "    def deep(self):\n"
                "        pass\n"
                "\n"
                "class B(A):\n"
                "    pass\n"
                "\n"
                "class C(B):\n"
                "    def run(self):\n"
                "        self.deep()\n"
            )
        },
    )
    assert find(edges_of(db), "C.run", "self.deep")["dst"] == "m:A.deep"


def test_a_cyclic_hierarchy_terminates(tmp_path: Path) -> None:
    """Nonsense input must not hang the indexer.

    `class A(B)` / `class B(A)` is not valid Python, but a half-written file on
    disk is exactly what an editor-triggered reindex sees.
    """
    db = build(
        tmp_path,
        {"m.py": "class A(B):\n    def run(self):\n        self.gone()\n\nclass B(A):\n    pass\n"},
    )
    assert edges_of(db), "the file must still produce a graph"


def test_a_closed_hierarchy_without_the_member_refuses(tmp_path: Path) -> None:
    """Knowing the whole hierarchy means absence is an answer, not a shrug.

    `self.helper()` inside a class whose every ancestor is in this repo, none of
    which defines `helper`, must not be matched to an unrelated module-level
    function that happens to share the name.
    """
    db = build(
        tmp_path,
        {
            "m.py": (
                "def helper():\n"
                "    pass\n"
                "\n"
                "class Base:\n"
                "    pass\n"
                "\n"
                "class Child(Base):\n"
                "    def run(self):\n"
                "        self.helper()\n"
            )
        },
    )
    edge = find(edges_of(db), "Child.run", "self.helper")
    assert edge["dst"] is None
    assert edge["reason"] == "unresolved"


def test_an_open_hierarchy_still_falls_through(tmp_path: Path) -> None:
    """A base we cannot see means absence proves nothing, so keep guessing.

    Subclassing `BaseModel` or `http.Handler` is the normal case; refusing there
    would trade a weak answer for no answer at all.
    """
    db = build(
        tmp_path,
        {
            "m.py": (
                "from thirdparty import BaseModel\n"
                "\n"
                "def helper():\n"
                "    pass\n"
                "\n"
                "class Child(BaseModel):\n"
                "    def run(self):\n"
                "        self.helper()\n"
            )
        },
    )
    edge = find(edges_of(db), "Child.run", "self.helper")
    assert edge["reason"] != "unresolved", "an unknown base must not license a refusal"


def test_only_a_pinned_owner_may_refuse(tmp_path: Path) -> None:
    """A receiver that merely matched some container's bare name cannot refuse.

    gin has both a `render.JSON` struct and a `binding.JSON` variable. Treating
    the struct as the owner of `JSON.Bind` and then *suppressing* the answer is
    worse than offering a weak one, because nothing downstream can correct it.
    """
    db = build(
        tmp_path,
        {
            "a/__init__.py": "",
            "a/render.py": "class Thing:\n    pass\n",
            "b/__init__.py": "",
            "b/other.py": "class Thing:\n    pass\n",
            "b/use.py": "def go():\n    Thing.method()\n",
            "b/impl.py": "class Real:\n    def method(self):\n        pass\n",
        },
    )
    edge = find(edges_of(db), "go", "Thing.method")
    assert edge["reason"] != "unresolved", "an ambiguous owner name must not refuse"


def test_inherited_sits_between_a_direct_hit_and_locality() -> None:
    assert CONFIDENCE["inherited"] < CONFIDENCE["receiver-type"]
    assert CONFIDENCE["inherited"] > CONFIDENCE["same-file"]


def test_python_relative_import_from_a_module_resolves(tmp_path: Path) -> None:
    """`from .other import work` inside `pkg/mod.py` means `pkg.other`.

    It used to be resolved against the *module* rather than its package, giving
    `pkg.mod.other`, missing, and reporting flask's own internals as third-party
    imports. That in turn broke every rule downstream that asks "is this ours?".
    """
    db = build(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/other.py": "def work():\n    pass\n",
            "src/pkg/mod.py": "from .other import work\n\ndef go():\n    work()\n",
        },
    )
    edge = find(edges_of(db), "go", "work")
    assert edge["reason"] == "import"
    assert edge["dst"] == "pkg.other:work"


def test_python_dotdot_import_walks_one_package_up(tmp_path: Path) -> None:
    db = build(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/util.py": "def work():\n    pass\n",
            "src/pkg/sub/__init__.py": "",
            "src/pkg/sub/mod.py": "from ..util import work\n\ndef go():\n    work()\n",
        },
    )
    assert find(edges_of(db), "go", "work")["dst"] == "pkg.util:work"


def test_a_package_init_treats_one_dot_as_itself(tmp_path: Path) -> None:
    """`pkg/__init__.py` *is* the package, so `.mod` is `pkg.mod`, not `mod`."""
    db = build(
        tmp_path,
        {
            "src/pkg/__init__.py": "from .mod import work\n\ndef go():\n    work()\n",
            "src/pkg/mod.py": "def work():\n    pass\n",
        },
    )
    assert find(edges_of(db), "go", "work")["dst"] == "pkg.mod:work"


def test_a_hierarchy_ending_outside_the_repo_is_external(tmp_path: Path) -> None:
    """ "That method is unittest's" beats "no idea", and it is provable.

    Django's `self.assertEqual` reaches `unittest.TestCase` through several
    in-repo base classes. Walking that chain accounts for 15k call sites that
    used to read as a shrug.
    """
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/base.py": "import unittest\n\nclass SimpleCase(unittest.TestCase):\n    pass\n",
            "pkg/mid.py": "from pkg.base import SimpleCase\n\nclass Case(SimpleCase):\n    pass\n",
            "pkg/test_thing.py": (
                "from pkg.mid import Case\n\n"
                "class ThingTests(Case):\n"
                "    def test_it(self):\n"
                "        self.assertEqual(1, 1)\n"
            ),
        },
    )
    edge = find(edges_of(db), "ThingTests.test_it", "self.assertEqual")
    assert edge["reason"] == "external"
    assert edge["dst"] is None


def test_an_external_base_does_not_swallow_an_in_repo_method(tmp_path: Path) -> None:
    """Reaching outside must not stop us finding what *is* ours on the way."""
    db = build(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/base.py": (
                "import unittest\n\n"
                "class SimpleCase(unittest.TestCase):\n"
                "    def helper(self):\n"
                "        pass\n"
            ),
            "pkg/test_thing.py": (
                "from pkg.base import SimpleCase\n\n"
                "class ThingTests(SimpleCase):\n"
                "    def test_it(self):\n"
                "        self.helper()\n"
            ),
        },
    )
    edge = find(edges_of(db), "ThingTests.test_it", "self.helper")
    assert edge["reason"] == "inherited"
    assert edge["dst"] == "pkg.base:SimpleCase.helper"
