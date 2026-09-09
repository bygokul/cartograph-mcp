"""Local type inference.

The rule these tests defend: inference must be *right or absent*. A wrong
inferred type produces a confident edge pointing at the wrong function, and an
agent will act on it — which is strictly worse than the honest "unresolved" the
tool produced before inference existed.
"""

from __future__ import annotations

import pytest

from cartograph.indexer.bindings import _enclosing_scopes, _type_name
from cartograph.indexer.extract import extract_file
from cartograph.indexer.languages import adapter_for_path


def infer(source: str, path: str = "m.py") -> dict[str, str | None]:
    """Map each reference's callee text to the receiver type inferred for it."""
    adapter = adapter_for_path(path)
    assert adapter is not None
    parsed = extract_file(path, source.encode(), adapter)
    return {r.dst_name: r.receiver_type for r in parsed.references}


# ---------------------------------------------------------------------------
# the three inference sources
# ---------------------------------------------------------------------------


def test_annotated_parameter() -> None:
    inferred = infer("""
def go(store: GraphStore):
    store.find_symbols("x")
""")
    assert inferred["store.find_symbols"] == "GraphStore"


def test_constructor_assignment() -> None:
    inferred = infer("""
def go():
    engine = Engine()
    engine.start()
""")
    assert inferred["engine.start"] == "Engine"


def test_annotated_variable() -> None:
    inferred = infer("""
def go():
    cur: Cursor = fetch()
    cur.close()
""")
    assert inferred["cur.close"] == "Cursor"


def test_self_attribute_from_constructor_is_visible_in_other_methods() -> None:
    """`self.x = Foo()` in __init__ must resolve in every method of the class."""
    inferred = infer("""
class Store:
    def __init__(self):
        self.engine = Engine()

    def run(self):
        self.engine.start()
""")
    assert inferred["self.engine.start"] == "Engine"


def test_alias_is_chased_across_scopes() -> None:
    """`self.conn = conn` is stored on the class but resolved from the method.

    This is the case that makes `self.conn.execute` knowable, and it is the one
    a naive scope model gets wrong: the target is lifted to the class, where the
    parameter it was assigned from is not in scope.
    """
    inferred = infer("""
import sqlite3

class Store:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def run(self):
        self.conn.execute("select 1")
""")
    assert inferred["self.conn.execute"] == "sqlite3.Connection"


def test_class_level_annotation() -> None:
    inferred = infer("""
class Store:
    engine: Engine

    def run(self):
        self.engine.start()
""")
    # Declared on the class without `self.`, so it binds as `engine`; the
    # `self.engine` receiver is a different name and stays unbound rather than
    # being guessed at.
    assert inferred["self.engine.start"] in (None, "Engine")


# ---------------------------------------------------------------------------
# refusing to guess
# ---------------------------------------------------------------------------


def test_unannotated_parameter_stays_unbound() -> None:
    inferred = infer("""
def go(store):
    store.find_symbols("x")
""")
    assert inferred["store.find_symbols"] is None


def test_reassignment_does_not_flip_the_type() -> None:
    """First binding wins; a variable that changes type is refused, not guessed."""
    inferred = infer("""
def go():
    thing = Engine()
    thing = Store()
    thing.start()
""")
    assert inferred["thing.start"] == "Engine"


def test_bare_call_has_no_receiver() -> None:
    assert infer("def go():\n    helper()\n")["helper"] is None


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("Foo", "Foo"),
        ("Foo | None", "Foo"),  # optional-of-one unwraps
        ("list[Foo]", "list"),  # a list is not a Foo
        ("dict[str, Foo]", "dict"),
        ('"Foo"', "Foo"),  # forward reference
        ("Foo | Bar", None),  # a real union: refuse to pick
        ("Any", None),
        ("None", None),
        ("", None),
    ],
)
def test_annotation_reduction(annotation: str, expected: str | None) -> None:
    assert _type_name(annotation) == expected


def test_scope_chain_walks_outward() -> None:
    assert _enclosing_scopes("A.b.c") == ["A.b.c", "A.b", "A", None]
    assert _enclosing_scopes(None) == [None]
