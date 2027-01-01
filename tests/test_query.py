"""Checks for the before/after query parser and query cleaning.

    python -m pytest tests -q      (or: python tests/test_query.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidret.query import parse  # noqa: E402
from vidret.searcher import clean_query  # noqa: E402

CASES = [
    # (query, relation, refs)
    ("Show a pedestrian walking left across the foreground after the bus and bicycle are gone.",
     "after_gone", ["a bus", "a bicycle"]),
    ("Find someone opening a door after the guard leaves", "after_gone", ["a guard"]),
    ("Find a person sitting down right after the bus leaves.", "after_gone", ["a bus"]),
    ("Show the car parked before the truck arrives.", "before_appear", ["a truck"]),
    ("Show a man crossing the road after the bus passes.", "after", ["a bus passes"]),
    # checkpoint 4: arrival, and the clause placed first
    ("Show the dark-clothed person walking left across the open gym floor toward the drinks table "
     "after someone in light blue has arrived there.", "after_appear", ["a person in light blue"]),
    ("After bending down over a black bag, show the customer upright again with the bag on "
     "their shoulder at the snack table.", "after", ["a person bending down over a black bag"]),
    ("After the bus leaves, show a man crossing.", "after_gone", ["a bus"]),
    ("Before the truck arrives, find the empty lot.", "before_appear", ["a truck"]),
    ("Show the bus crossing in front of the orange lift, before the cyclist appears.",
     "before_appear", ["a cyclist"]),
    # no temporal meaning: must be left alone
    ("Find the indoor waiting area with several rows of benches.", None, []),
    ("Find a person seated on a pink or red bench near a window.", None, []),
    ("Find a person standing before a door.", None, []),
    ("Show a dog running after a ball.", None, []),
    ("Find the moment right after lunch", None, []),
]


def test_parse():
    for text, rel, refs in CASES:
        pq = parse(text)
        assert pq.relation == rel, (text, pq)
        assert pq.refs == refs, (text, pq)
        if rel is None:
            assert pq.main == text.strip()


def test_clean_query():
    assert clean_query("Find the indoor waiting area.") == "the indoor waiting area"
    assert clean_query("Show me a white bus!") == "a white bus"
    assert clean_query("Where is the red car?") == "the red car"
    assert clean_query("a white bus") == "a white bus"
    assert clean_query("Find") == "Find"  # never returns an empty query


if __name__ == "__main__":
    test_parse()
    test_clean_query()
    print("ok")
