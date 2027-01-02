"""PR-scoped test suggestions use exact Git paths and indexed import evidence."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from cartograph.changed import (
    ChangedReport,
    ChangedSinceError,
    SuggestedTest,
    changed_paths,
    render_report,
    render_report_json,
    suggest_tests,
)
from cartograph.cli import app
from cartograph.graph.store import GraphStore
from cartograph.indexer.pipeline import index_repo
from cartograph.service import Cartograph


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=True, text=True, timeout=30
    ).stdout.strip()


def write(root: Path, files: dict[str, str]) -> None:
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")


def commit(root: Path) -> str:
    git(root, "add", "-A")
    git(root, "commit", "-qm", "fixture")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if shutil.which("git") is None:
        pytest.skip("Git not installed")
    home = tmp_path / "home"
    home.mkdir()
    # Use a local identity and reject ambient Git config and repository overrides.
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.name", "Fixture")
    git(root, "config", "user.email", "fixture@example.invalid")
    return root.resolve()


def test_git_scope_includes_net_tracked_and_nonignored_untracked(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = {"committed.py", "staged.py", "unstaged.py", "old.py", "deleted.py", "same.py"}
    write(repo, dict.fromkeys(names, "x = 1\n") | {".gitignore": "ignored.py\n"})
    base = commit(repo)
    assert changed_paths(repo, base) == (base, [])

    write(repo, {"committed.py": "x = 2\n"})
    commit(repo)
    write(repo, {"staged.py": "x = 2\n"})
    git(repo, "add", "staged.py")
    git(repo, "mv", "old.py", "new.py")
    (repo / "deleted.py").unlink()
    odd = "space [blue].py"
    write(repo, {"unstaged.py": "x = 2\n", odd: "x = 2\n", "ignored.py": "x = 2\n"})

    # These must not redirect our explicit root and commit to a different index.
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    ):
        monkeypatch.setenv(key, str(repo / "wrong"))
    assert changed_paths(repo, base) == (
        base,
        sorted({odd, "committed.py", "staged.py", "unstaged.py", "old.py", "new.py", "deleted.py"}),
    )


def test_suggests_closest_tests_dedupes_and_accounts_for_every_path(repo: Path) -> None:
    write(
        repo,
        {
            "a.py": "x = 1\n",
            "b.py": "x = 1\n",
            "c.py": "x = 1\n",
            "old.py": "x = 1\n",
            "rename_me.py": "x = 1\n",
            "unused.py": "x = 1\n",
            "bridge_a.py": "import a\n",
            "bridge_c.py": "import c\n",
            "test_shared.py": "import a\nimport b\n",
            "test_best.py": "import bridge_a\nimport b\n",
            "test_far.py": "import bridge_c\n",
            "test_old.py": "import old\n",
            "test_renamed.py": "import rename_me\n",
            "test_removed.py": "import a\n",
            "test_changed.py": "def test_thing(): pass\n",
            "src/helper.py": "x = 1\n",
            "test_decoy.py": "import helper\n",
        },
    )
    base = commit(repo)
    write(
        repo,
        {
            "b.py": "x = 2\n",
            "c.py": "x = 2\n",
            "unused.py": "x = 2\n",
            "test_changed.py": "def test_thing(): assert True\n",
        },
    )
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    # Use old graph evidence for a stale source, a deleted source, and old side
    # of a rename. The new side and exact-name/fuzzy-match decoy have no entry.
    write(repo, {"a.py": "x = 3\n", "helper.py": "x = 2\n"})
    (repo / "old.py").unlink()
    (repo / "test_removed.py").unlink()
    git(repo, "mv", "rename_me.py", "renamed.py")

    with Cartograph.load(db) as graph:
        depth1 = suggest_tests(graph, base, depth=1)
        report = suggest_tests(graph, base, depth=2)
    assert [(t.path, t.changed_path, t.distance) for t in report.tests] == [
        ("test_changed.py", "test_changed.py", 0),
        ("test_best.py", "b.py", 1),
        ("test_old.py", "old.py", 1),
        ("test_renamed.py", "rename_me.py", 1),
        ("test_shared.py", "a.py", 1),
        ("test_far.py", "c.py", 2),
    ]
    info = {f.path: (f.tests, f.gap) for f in report.files}
    assert info == {
        "a.py": (2, "stale index (file has changed)"),
        "b.py": (2, None),  # still counted, even when it loses a tie for test_shared
        "c.py": (1, None),
        "helper.py": (None, "not indexed"),
        "old.py": (1, "deleted or missing from working tree"),
        "rename_me.py": (1, "deleted or missing from working tree"),
        "renamed.py": (None, "not indexed"),
        "test_changed.py": (1, None),
        "test_removed.py": (0, "deleted or missing from working tree"),
        "unused.py": (0, None),
    }
    assert report.unavailable_tests == {"test_removed.py": "deleted or missing from working tree"}
    assert {f.path: f.tests for f in depth1.files}["c.py"] == 0
    assert not any(t.path == "test_far.py" for t in depth1.tests)

    # The CLI can locate the repo from its explicit index even from elsewhere.
    result = CliRunner().invoke(
        app, ["blast", "--changed-since", base, "--db", str(db), "--depth", "2"]
    )
    assert result.exit_code == 0, result.output
    assert "Warning: coverage gaps" in result.stdout
    assert "b.py — 2 test(s) reached" in result.stdout
    assert "test_shared.py — direct import of a.py" in result.stdout
    assert "test_changed.py — changed test" in result.stdout
    assert "helper.py — not indexed" in result.stdout
    assert "unused.py — no test reached" in result.stdout
    assert "Run the full CI suite" in result.stdout
    assert f"Repository: {repo}" in result.stdout
    assert "removes old evidence for deleted or renamed paths" in result.stdout

    args = ["blast", "--changed-since", base, "--db", str(db), "--depth", "2", "--json"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert not result.stderr
    assert str(repo) not in result.stdout
    report_json = json.loads(result.stdout)
    assert set(report_json) == {
        "schema_version",
        "base",
        "depth",
        "limitation",
        "changed",
        "tests",
        "unavailable_tests",
        "importer_gaps",
    }
    assert report_json["schema_version"] == 1
    assert report_json["base"] == base and report_json["depth"] == 2
    assert "Run the full CI suite." in report_json["limitation"]
    assert report_json["changed"] == [
        {"path": path, "tests_reached": count, "gap": gap}
        for path, (count, gap) in sorted(info.items())
    ]
    assert report_json["tests"] == [
        {"path": "test_changed.py", "target": "test_changed.py", "distance": 0, "chain": []},
        {
            "path": "test_best.py",
            "target": "b.py",
            "distance": 1,
            "chain": [{"path": "test_best.py", "line": 2}],
        },
        {
            "path": "test_old.py",
            "target": "old.py",
            "distance": 1,
            "chain": [{"path": "test_old.py", "line": 1}],
        },
        {
            "path": "test_renamed.py",
            "target": "rename_me.py",
            "distance": 1,
            "chain": [{"path": "test_renamed.py", "line": 1}],
        },
        {
            "path": "test_shared.py",
            "target": "a.py",
            "distance": 1,
            "chain": [{"path": "test_shared.py", "line": 1}],
        },
        {
            "path": "test_far.py",
            "target": "c.py",
            "distance": 2,
            "chain": [{"path": "test_far.py", "line": 1}, {"path": "bridge_c.py", "line": 1}],
        },
    ]
    assert report_json["unavailable_tests"] == [
        {"path": "test_removed.py", "reason": "deleted or missing from working tree"}
    ]
    assert report_json["importer_gaps"] == []
    assert CliRunner().invoke(app, args).stdout == result.stdout

    # Refresh captures the current tree, not the old import graph of deleted paths.
    index_repo(repo, db_path=db)
    with Cartograph.load(db) as graph:
        refreshed = suggest_tests(graph, base, depth=2)
    assert {f.path: f.gap for f in refreshed.files}["old.py"] == "not indexed"
    assert {f.path: f.gap for f in refreshed.files}["rename_me.py"] == "not indexed"
    assert not {"test_old.py", "test_renamed.py"} & {t.path for t in refreshed.tests}


def test_does_not_read_symlink_or_suggest_unsafe_test(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cartograph import changed

    write(repo, {"lib.py": "x = 1\n", "test_link.py": "import lib\n", "test_ok.py": "import lib\n"})
    base = commit(repo)
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    outside = repo.parent / "outside.py"
    outside.write_text("# synthetic sentinel\n", encoding="utf-8")
    link = repo / "test_link.py"
    link.unlink()
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks not supported")
    write(repo, {"lib.py": "x = 2\n"})
    checked: list[Path] = []
    original = changed._hash_gap

    def hash_gap(path: Path, expected: str) -> tuple[bool, str | None]:
        checked.append(path)
        assert path != link and path != outside
        return original(path, expected)

    monkeypatch.setattr(changed, "_hash_gap", hash_gap)
    with Cartograph.load(db) as graph:
        report = suggest_tests(graph, base, depth=1)
    assert checked == [repo / "lib.py", repo / "test_ok.py"]
    assert [t.path for t in report.tests] == ["test_ok.py"]
    assert report.unavailable_tests == {"test_link.py": "unsafe path (symlink)"}
    assert {f.path: f.tests for f in report.files} == {"lib.py": 1, "test_link.py": 0}


def test_cli_clean_and_literal_paths(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(repo, {"base.py": "x = 1\n"})
    base = commit(repo)
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    runner = CliRunner()
    args = ["blast", "--changed-since", base, "--db", str(db)]
    clean = runner.invoke(app, args)
    assert clean.exit_code == 0, clean.output
    assert "No changes found" in clean.stdout
    assert "no tests are needed" in clean.stdout
    assert "Warning: coverage gaps" not in clean.stdout

    odd = "space [blue].py" if os.name == "nt" else "space [blue] :cat:\nline.py"
    write(repo, {odd: "x = 1\n"})
    monkeypatch.setattr("cartograph.cli.console", Console(width=50))
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    shown = odd if odd.isprintable() else repr(odd)
    assert f"{shown} — not indexed" in result.stdout
    assert "🐈" not in result.stdout


def test_cli_validation_and_repository_errors(repo: Path) -> None:
    write(repo, {"pkg/mod.py": "x = 1\n"})
    base = commit(repo)
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    runner = CliRunner()

    for args in ([], ["mod", "--changed-since", base], ["--changed-since", base, "--limit", "60"]):
        result = runner.invoke(app, ["blast", *args, "--db", str(db)])
        assert result.exit_code == 2, result.output
    for ref in ("no-such-ref", "--help"):
        result = runner.invoke(app, ["blast", f"--changed-since={ref}", "--db", str(db)])
        assert result.exit_code == 1, result.output
        assert "invalid or unavailable Git commit ref" in result.stderr

    with GraphStore.open(db) as store:
        store.conn.execute("DELETE FROM meta WHERE key = 'root'")
    result = runner.invoke(app, ["blast", "--changed-since", base, "--db", str(db)])
    assert result.exit_code == 1, result.output
    assert "index has no repository root" in result.stderr

    for root in (repo / "pkg", repo.parent / "no-git"):
        root.mkdir(exist_ok=True)
        index_repo(root, db_path=db, force=True)
        result = runner.invoke(app, ["blast", "--changed-since", base, "--db", str(db)])
        assert result.exit_code == 1, result.output
        assert "Git working-tree root" in result.stderr


def test_index_root_must_not_be_redirected_by_symlink(repo: Path) -> None:
    write(repo, {"lib.py": "x = 1\n"})
    base = commit(repo)
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    moved = repo.parent / "moved"
    repo.rename(moved)
    try:
        repo.symlink_to(moved, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("directory symlinks not supported")
    with (
        Cartograph.load(db) as graph,
        pytest.raises(ChangedSinceError, match="indexed repository root changed"),
    ):
        suggest_tests(graph, base, depth=1)


def test_compares_original_commit_even_with_git_replace(repo: Path) -> None:
    write(repo, {"lib.py": "x = 1\n"})
    base = commit(repo)
    write(repo, {"lib.py": "x = 2\n"})
    head = commit(repo)
    git(repo, "replace", base, head)
    assert changed_paths(repo, base) == (base, ["lib.py"])


def test_indirect_tests_share_one_query_and_show_shortest_indexed_chains(repo: Path) -> None:
    files = {
        "core.py": "import arm_a\n",  # Cycle through the changed file.
        "arm_a.py": "import a_loop\nimport core\n",
        "arm_b.py": "import core\n",
        "a_loop.py": "import arm_a\n",  # Sorts first but is never one hop closer.
        "mid.py": "import a_loop\nimport arm_b\nimport arm_a\nimport arm_a\n",
        "other.py": "x = 1\n",
        "mid_other.py": "import other\n",
        "test_direct.py": "import core\n",
        "test_one.py": "import mid\n",
        "test_two.py": "import mid\n",
        "test_other.py": "import mid_other\n",
        "test_both.py": "import mid\nimport mid_other\n",
    }
    write(repo, files)
    base = commit(repo)
    write(repo, {"core.py": "import arm_a\nx = 2\n", "other.py": "x = 2\n"})
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    counts = []
    for depth in (1, 3):
        seen: list[str] = []
        with Cartograph.load(db) as graph:
            graph.store.conn.set_trace_callback(seen.append)
            report = suggest_tests(graph, base, depth=depth)
            counts.append(len(seen))
    assert counts[1] == counts[0]  # Extra hops and tests need no extra queries.
    rest = (("mid.py", 3), ("arm_a.py", 2))
    assert [(t.path, t.changed_path, t.distance, t.chain) for t in report.tests] == [
        ("test_direct.py", "core.py", 1, (("test_direct.py", 1),)),
        ("test_both.py", "other.py", 2, (("test_both.py", 2), ("mid_other.py", 1))),
        ("test_other.py", "other.py", 2, (("test_other.py", 1), ("mid_other.py", 1))),
        ("test_one.py", "core.py", 3, (("test_one.py", 1), *rest)),
        ("test_two.py", "core.py", 3, (("test_two.py", 1), *rest)),
    ]
    assert (
        "  test_one.py — 3 import hops of core.py\n"
        "      via indexed imports: test_one.py:1 -> mid.py:3 -> arm_a.py:2 -> core.py\n"
        "  test_two.py — 3 import hops of core.py\n"
    ) in render_report(report, depth=3)


def test_displayed_importers_outside_diff_can_be_stale(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cartograph import changed

    write(
        repo,
        {
            "alpha.py": "x = 1\n",
            "zeta.py": "x = 1\n",
            "spare.py": "x = 1\n",
            "via.py": "import spare\n",
            "test_direct.py": "import zeta\nimport alpha\nimport alpha\n",
            "test_via.py": "import via\n",
            "test_second.py": "import via\n",
        },
    )
    base = commit(repo)
    write(
        repo,
        {
            "alpha.py": "x = 2\n",
            "zeta.py": "x = 2\n",
            "via.py": "# stale route\nimport alpha\n",
            "test_direct.py": "# shifted line\nimport zeta\nimport alpha\nimport alpha\n",
        },
    )
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    git(repo, "restore", "via.py", "test_direct.py")
    checked: list[Path] = []
    original = changed._hash_gap

    def hash_gap(path: Path, expected: str) -> tuple[bool, str | None]:
        checked.append(path)
        return original(path, expected)

    monkeypatch.setattr(changed, "_hash_gap", hash_gap)
    with Cartograph.load(db) as graph:
        report = suggest_tests(graph, base, depth=2)
    assert {f.path for f in report.files} == {"alpha.py", "zeta.py"}
    assert report.tests[0].chain == (("test_direct.py", 3),)
    assert {t.path for t in report.tests} == {"test_direct.py", "test_via.py", "test_second.py"}
    assert report.importer_gaps == dict.fromkeys(
        ("test_direct.py", "via.py"), "stale index (file has changed)"
    )
    assert len(checked) == len(set(checked)) == 6  # shared bridge read once
    rendered = render_report(report, depth=2)
    assert "Warning: coverage gaps" in rendered
    assert "test_direct.py:3 -> alpha.py" in rendered
    assert "Indexed import evidence gaps (outside changed paths):" in rendered
    assert "via.py — stale index (file has changed)" in rendered
    assert json.loads(render_report_json(report, depth=2))["importer_gaps"] == [
        {"path": "test_direct.py", "reason": "stale index (file has changed)"},
        {"path": "via.py", "reason": "stale index (file has changed)"},
    ]

    index_repo(repo, db_path=db)
    with Cartograph.load(db) as graph:
        refreshed = suggest_tests(graph, base, depth=2)
    assert [t.path for t in refreshed.tests] == ["test_direct.py"]
    assert refreshed.tests[0].chain == (("test_direct.py", 2),)
    assert not refreshed.importer_gaps
    assert "Warning: coverage gaps" not in render_report(refreshed, depth=2)


def test_unreadable_displayed_test_outside_diff_keeps_advisory_suggestion(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cartograph import changed

    write(repo, {"core.py": "x = 1\n", "test_core.py": "import core\n"})
    base = commit(repo)
    write(repo, {"core.py": "x = 2\n"})
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    original = changed._hash_gap

    def hash_gap(path: Path, expected: str) -> tuple[bool, str | None]:
        if path.name == "test_core.py":
            return False, "file could not be read safely"
        return original(path, expected)

    monkeypatch.setattr(changed, "_hash_gap", hash_gap)
    with Cartograph.load(db) as graph:
        report = suggest_tests(graph, base, depth=1)
    assert report.files[0].tests == 1
    assert [t.path for t in report.tests] == ["test_core.py"]
    assert report.importer_gaps == {"test_core.py": "file could not be read safely"}
    assert not report.unavailable_tests


def test_importer_added_after_hash_snapshot_reports_gap(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(
        repo,
        {"core.py": "x = 1\n", "bridge.py": "import core\n", "test_core.py": "import bridge\n"},
    )
    base = commit(repo)
    write(repo, {"core.py": "x = 2\n"})
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    original = GraphStore.file_hashes

    def earlier_hashes(store: GraphStore) -> dict[str, str]:
        return {p: h for p, h in original(store).items() if p != "bridge.py"}

    monkeypatch.setattr(GraphStore, "file_hashes", earlier_hashes)
    with Cartograph.load(db) as graph:
        report = suggest_tests(graph, base, depth=2)
    assert [t.path for t in report.tests] == ["test_core.py"]
    assert report.importer_gaps == {"bridge.py": "index changed during report (rerun)"}


def test_missing_displayed_bridge_outside_diff_reports_gap(repo: Path) -> None:
    write(repo, {"core.py": "x = 1\n", "test_core.py": "import bridge\n"})
    base = commit(repo)
    write(repo, {"core.py": "x = 2\n", "bridge.py": "import core\n"})
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    (repo / "bridge.py").unlink()
    with Cartograph.load(db) as graph:
        report = suggest_tests(graph, base, depth=2)
    assert [f.path for f in report.files] == ["core.py"]
    assert [t.path for t in report.tests] == ["test_core.py"]
    assert report.importer_gaps == {"bridge.py": "deleted or missing from working tree"}
    result = CliRunner().invoke(
        app, ["blast", "--changed-since", base, "--db", str(db), "--depth", "2"]
    )
    assert result.exit_code == 0, result.output
    assert "Indexed import evidence gaps (outside changed paths):" in result.stdout
    assert "bridge.py — deleted or missing from working tree" in result.stdout


def test_chain_quotes_unprintable_paths() -> None:
    test = SuggestedTest("test_x.py", "core\n.py", 2, (("test_x.py", 3), ("mid\x1b.py", 2)))
    report = ChangedReport(Path("/repo"), "0" * 40, [], [test], {}, {"mid\x1b.py": "stale index"})
    trail = "test_x.py:3 -> 'mid\\x1b.py':2 -> 'core\\n.py'"
    rendered = render_report(report, depth=2)
    assert f"      via indexed imports: {trail}\n" in rendered
    assert "mid\\x1b.py' — stale index" in rendered
    assert "\x1b" not in rendered


def test_changed_json_literal_paths_and_errors(repo: Path) -> None:
    write(repo, {"lib.py": "x = 1\n"})
    base = commit(repo)
    db = repo.parent / "graph.db"
    index_repo(repo, db_path=db)
    runner = CliRunner()
    args = ["blast", "--changed-since", "HEAD", "--db", str(db), "--json"]
    clean = runner.invoke(app, args)
    assert clean.exit_code == 0, clean.output
    report = json.loads(clean.stdout)
    assert report["base"] == base
    assert report["changed"] == report["tests"] == []
    assert report["importer_gaps"] == report["unavailable_tests"] == []

    paths = ["入口 [red].py"]
    if os.name != "nt":
        paths.append("line\n[red]\x1b.py")
    if sys.platform == "linux":
        paths.append(os.fsdecode(b"invalid-\xff.py"))
    for path in paths:
        write(repo, {path: "x = 1\n"})
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert not result.stderr and "\x1b" not in result.stdout
    assert str(repo) not in result.stdout
    assert result.stdout.isascii()
    assert json.loads(result.stdout)["changed"] == [
        {"path": path, "tests_reached": None, "gap": "not indexed"} for path in sorted(paths)
    ]

    for argv, code in (
        (["blast", "lib.py", "--db", str(db), "--json"], 2),
        ([*args, "--limit", "60"], 2),
        (["blast", "--json"], 2),
        (["blast", "--changed-since", "bad-ref", "--db", str(db), "--json"], 1),
        (["blast", "--changed-since", base, "--db", str(db.parent / "missing.db"), "--json"], 2),
    ):
        invalid = runner.invoke(app, argv)
        assert invalid.exit_code == code, invalid.output
        assert not invalid.stdout
        assert invalid.stderr
