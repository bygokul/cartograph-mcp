"""Advisory test selection for a Git diff, using the existing import graph."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from cartograph.indexer.walker import MAX_FILE_BYTES
from cartograph.service import Cartograph


class ChangedSinceError(RuntimeError):
    """Cannot establish the requested Git comparison."""


@dataclass(frozen=True, slots=True)
class ChangedFile:
    path: str
    tests: int | None  # None means not in the index, so no evidence is available.
    gap: str | None = None


@dataclass(frozen=True, slots=True)
class SuggestedTest:
    path: str
    changed_path: str
    distance: int
    chain: tuple[tuple[str, int], ...] = ()  # Indexed (importer, line) for each import hop.


@dataclass(slots=True)
class ChangedReport:
    root: Path
    base: str
    files: list[ChangedFile]
    tests: list[SuggestedTest]
    unavailable_tests: dict[str, str]
    importer_gaps: dict[str, str] = field(default_factory=dict)


_GIT_OVERRIDES = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    }
)


def _git(root: Path, args: list[str], error: str) -> bytes:
    # Do not let an inherited Git environment silently redirect the comparison
    # to a different repository, index, or object store. No fetch or index refresh.
    env = {key: value for key, value in os.environ.items() if key not in _GIT_OVERRIDES}
    env["GIT_NO_LAZY_FETCH"] = "1"
    try:
        proc = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "--no-replace-objects",
                "-c",
                "core.fsmonitor=false",
                "-C",
                str(root),
                *args,
            ],
            capture_output=True,
            check=True,
            timeout=60,
            env=env,
        )
    except FileNotFoundError as exc:
        raise ChangedSinceError("Git is required for --changed-since") from exc
    except subprocess.TimeoutExpired as exc:
        raise ChangedSinceError("Git comparison timed out") from exc
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise ChangedSinceError(error) from exc
    return proc.stdout


def changed_paths(root: Path, ref: str) -> tuple[str, list[str]]:
    """Net tracked changes to the working tree, plus nonignored untracked paths."""
    root_error = "the index must cover a Git working-tree root; run cartograph index <repo>"
    inside = _git(root, ["rev-parse", "--is-inside-work-tree"], root_error)
    top = _git(root, ["rev-parse", "--show-toplevel"], root_error)
    try:
        if (
            inside.strip() != b"true"
            or Path(os.fsdecode(top.removesuffix(b"\n"))).resolve() != root
        ):
            raise ChangedSinceError(root_error)
    except (OSError, RuntimeError) as exc:
        raise ChangedSinceError(root_error) from exc

    commit = _git(
        root,
        ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        "invalid or unavailable Git commit ref",
    ).strip()
    if re.fullmatch(rb"[0-9a-f]{40}|[0-9a-f]{64}", commit) is None:
        raise ChangedSinceError("invalid or unavailable Git commit ref")
    base = commit.decode("ascii")
    tracked = _git(
        root,
        [
            "diff",
            "--name-only",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            "-z",
            base,
            "--",
        ],
        "could not compare the Git working tree to the requested commit",
    )
    untracked = _git(
        root,
        ["ls-files", "--others", "--exclude-standard", "-z"],
        "could not list untracked Git files",
    )
    return base, sorted(
        {os.fsdecode(path) for data in (tracked, untracked) for path in data.split(b"\0") if path}
    )


def _regular_file(root: Path, path: str) -> tuple[Path | None, str | None]:
    """Check the canonical path and file type in the local working-tree snapshot.

    This is an advisory check, not an isolation boundary against concurrent changes.
    """
    relative = Path(path)
    candidate = root / relative
    if relative.anchor or ".." in relative.parts or not relative.parts:
        return None, "unsafe path"
    try:
        # root is canonical. Inequality also rejects symlinks that stay inside it.
        resolved = candidate.resolve()
        if resolved != candidate or not resolved.is_relative_to(root):
            return None, "unsafe path (symlink)"
        info = candidate.lstat()
        if not stat.S_ISREG(info.st_mode):
            return None, "unsafe path (not a regular file)"
        if info.st_size > MAX_FILE_BYTES:
            return None, "file too large to check against the index"
    except FileNotFoundError:
        return None, "deleted or missing from working tree"
    except (OSError, RuntimeError, ValueError):
        return None, "file could not be checked safely"
    return candidate, None


def _hash_gap(path: Path, expected: str) -> tuple[bool, str | None]:
    # Check the file type again on open. On platforms supporting O_NOFOLLOW and
    # O_NONBLOCK, a replaced leaf cannot redirect the read or block on a FIFO.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return False, "unsafe path (not a regular file)"
            data = source.read(MAX_FILE_BYTES + 1)
    except OSError:
        return False, "file could not be read safely"
    if len(data) > MAX_FILE_BYTES:
        return False, "file too large to check against the index"
    return True, (
        None if hashlib.sha256(data).hexdigest() == expected else "stale index (file has changed)"
    )


def suggest_tests(graph: Cartograph, ref: str, *, depth: int) -> ChangedReport:
    """Find tests in the indexed reverse-import graph, not in a historical graph.

    Deleted or stale indexed files are still useful entry points into the old
    graph. They are explicitly flagged. Missing graph entries make no guesses.
    """
    stored_root = graph.store.get_meta("root")
    if not stored_root or not Path(stored_root).is_absolute():
        raise ChangedSinceError("the index has no repository root; run cartograph index <repo>")
    try:
        root = Path(stored_root).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ChangedSinceError(
            "the indexed repository root is unavailable; reindex the repo"
        ) from exc
    if root != Path(stored_root):
        raise ChangedSinceError("the indexed repository root changed; reindex the repo")
    base, paths = changed_paths(root, ref)
    hashes = graph.store.file_hashes()
    test_paths = graph.store.test_paths()

    tests: dict[str, SuggestedTest] = {}
    files: list[ChangedFile] = []
    checked: dict[str, tuple[Path | None, str | None]] = {}
    unavailable_tests: dict[str, str] = {}

    def check(path: str) -> tuple[Path | None, str | None]:
        if path not in checked:
            checked[path] = _regular_file(root, path)
        return checked[path]

    # Preflight every changed indexed file before considering any test. A test
    # can also be an indirect dependent of another changed file.
    gaps: dict[str, str | None] = {}
    for path in paths:
        if path not in hashes:
            continue
        candidate, gap = check(path)
        if candidate is not None:
            readable, gap = _hash_gap(candidate, hashes[path])
            if not readable:
                checked[path] = (None, gap)
        gaps[path] = gap

    for path in paths:
        if path not in hashes:
            files.append(ChangedFile(path, None, "not indexed"))
            continue
        gap = gaps[path]

        steps = graph.store.import_steps(path, depth=depth)
        reached = {p: step.distance for p, step in steps.items() if p in test_paths}
        if path in test_paths:
            reached[path] = 0
        n = 0
        for test, distance in reached.items():
            file, problem = check(test)
            if file is None:
                unavailable_tests[test] = problem or "file unavailable"
                continue
            n += 1
            old = tests.get(test)
            if old is None or (distance, path) < (old.distance, old.changed_path):
                chain: list[tuple[str, int]] = []
                # Every edge reduces the distance by one, even in an import cycle.
                current = test
                while current != path:
                    step = steps[current]
                    chain.append((current, step.line))
                    current = step.target
                tests[test] = SuggestedTest(test, path, distance, tuple(chain))
        files.append(ChangedFile(path, n, gap))

    # Only inspect the importers on the winning displayed routes. Changed
    # paths already had their hashes checked; do not reread or scan the graph.
    importer_gaps: dict[str, str] = {}
    shown = {importer for test in tests.values() for importer, _ in test.chain}
    for importer in sorted(shown.difference(paths)):
        expected = hashes.get(importer)
        if expected is None:
            # A concurrent reindex may have added an importer after the hash read.
            importer_gaps[importer] = "index changed during report (rerun)"
            continue
        candidate, gap = check(importer)
        if candidate is not None:
            _, gap = _hash_gap(candidate, expected)
        if gap is not None:
            importer_gaps[importer] = gap

    return ChangedReport(
        root,
        base,
        files,
        sorted(tests.values(), key=lambda t: (t.distance, t.path)),
        unavailable_tests,
        importer_gaps,
    )


def _display_path(path: str) -> str:
    # Git -z supplies raw names. Quote control chars (including ESC and newline),
    # and undecodable bytes represented as surrogate escapes, before rendering.
    return path if path.isprintable() else repr(path)


_REPORT_LIMITATION = (
    "Uses the indexed import graph, not a historical or refreshed graph. "
    "Freshness checks cover only changed indexed paths and displayed importers; "
    "matching hashes do not prove current import resolution. "
    "Stale dependencies, dynamic calls and implicit test fixtures may be missed. "
    "Run the full CI suite."
)


def render_report_json(report: ChangedReport, *, depth: int) -> str:
    """Portable advisory report using literal repository-relative paths."""

    def gaps(items: dict[str, str]) -> list[dict[str, str]]:
        return [{"path": path, "reason": reason} for path, reason in sorted(items.items())]

    return json.dumps(
        {
            "schema_version": 1,
            "base": report.base,
            "depth": depth,
            "changed": [
                {"path": file.path, "tests_reached": file.tests, "gap": file.gap}
                for file in report.files
            ],
            "tests": [
                {
                    "path": test.path,
                    "target": test.changed_path,
                    "distance": test.distance,
                    "chain": [{"path": path, "line": line} for path, line in test.chain],
                }
                for test in report.tests
            ],
            "unavailable_tests": gaps(report.unavailable_tests),
            "importer_gaps": gaps(report.importer_gaps),
            "limitation": _REPORT_LIMITATION,
        },
        ensure_ascii=True,
        indent=2,
    )


def render_report(report: ChangedReport, *, depth: int) -> str:
    lines = [
        f"Changed-file test suggestions — working tree vs {report.base}",
        f"Repository: {_display_path(str(report.root))}",
        f"{len(report.files)} changed path(s); {len(report.tests)} suggested test file(s) "
        f"within {depth} import hop(s).",
    ]
    gaps = sum(file.gap is not None for file in report.files)
    if gaps or report.unavailable_tests or report.importer_gaps:
        lines.append(
            "Warning: coverage gaps, listed by path below. Reindexing captures edited "
            "and new supported files but removes old evidence for deleted or renamed paths."
        )
    lines.extend(["", "Tests to run first (closest indexed import evidence):"])
    if not report.tests:
        lines.append("  No tests suggested; this does not mean no tests are needed.")
    for test in report.tests:
        why = "direct import" if test.distance == 1 else f"{test.distance} import hops"
        evidence = (
            "changed test" if test.distance == 0 else f"{why} of {_display_path(test.changed_path)}"
        )
        lines.append(f"  {_display_path(test.path)} — {evidence}")
        if test.chain:
            hops = [f"{_display_path(path)}:{line}" for path, line in test.chain]
            trail = " -> ".join([*hops, _display_path(test.changed_path)])
            lines.append(f"      via indexed imports: {trail}")
    lines.extend(["", "Changed paths:"])
    if not report.files:
        lines.append("  No changes found in this Git comparison.")
    for file in report.files:
        outcome = (
            "not indexed"
            if file.tests is None
            else f"{file.tests} test(s) reached"
            if file.tests
            else "no test reached"
        )
        suffix = f"; {file.gap}" if file.gap and file.tests is not None else ""
        lines.append(f"  {_display_path(file.path)} — {outcome}{suffix}")
    if report.importer_gaps:
        lines.extend(["", "Indexed import evidence gaps (outside changed paths):"])
        lines.extend(
            f"  {_display_path(path)} — {reason}"
            for path, reason in sorted(report.importer_gaps.items())
        )
    if report.unavailable_tests:
        lines.extend(["", "Unavailable tests (not suggested):"])
        lines.extend(
            f"  {_display_path(path)} — {reason}"
            for path, reason in sorted(report.unavailable_tests.items())
        )
    lines.extend(["", _REPORT_LIMITATION])
    return "\n".join(lines)
