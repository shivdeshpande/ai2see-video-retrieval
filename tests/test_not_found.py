"""Checkpoint 3: NOT_FOUND. Investigated failure = Q14, a false match.

"Show a cyclist riding across the wooden floor of the gym." There is no
cyclist in the gym (V3); the only cyclist is outdoors in V2. The checkpoint-2
system answered FOUND V3 @ 48.5 s with score 0.131, higher than many genuine
answers, because the gym words dominate the sentence embedding. The fix
checks each noun phrase: "a cyclist" is matched better in V2 than in the
answer's video, so the answer is rejected.

    python tests/test_not_found.py      (model-free tests always run; the
                                         end-to-end ones need ./index)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vidret.phrases import noun_phrases  # noqa: E402
from vidret.query import parse  # noqa: E402


def test_phrases_split_object_from_scene():
    # the distinctive object must be its own phrase, separate from the scene
    assert noun_phrases("Show a cyclist riding across the wooden floor of the gym.") == \
        ["a cyclist", "a wooden floor", "a gym"]
    assert noun_phrases("Find a red bicycle parked beside the pink bench in the waiting room.") == \
        ["a red bicycle", "a pink bench", "a waiting room"]


def test_phrases_keep_descriptive_ing_words():
    # "-ing" before a noun describes it ("waiting room"), it is not a verb
    assert "a waiting room" in noun_phrases("a man reading while seated in a waiting room")
    assert "a parking lot" in noun_phrases("a white trailer building at the edge of a parking lot")
    assert noun_phrases("a small freestanding sign on a slim black pole")[0] == "a small freestanding sign"


def test_phrases_colour_alternatives_and_clothing():
    assert noun_phrases("a person seated on a pink or red bench near a window")[0] == "a pink or red bench"
    assert "a person in light blue" in noun_phrases("someone in light blue reaching toward the drinks")
    # comma lists are separate phrases; "top" is clothing, not a position
    assert noun_phrases("a person in a black jacket, green shoes and a high bun") == \
        ["a black jacket", "green shoes", "a high bun"]
    assert noun_phrases("a person in a red top standing on the floor")[0] == "a red top"


def test_phrases_drop_vague_words():
    assert noun_phrases("someone at the edge of the foreground") == []
    assert parse("Show a pedestrian walking left after the bus is gone.").main.endswith("walking left")


def _searcher():
    idx = Path(os.environ.get("VIDRET_INDEX", ROOT / "index"))
    if not (idx / "manifest.json").exists():
        return None
    from vidret.searcher import Searcher
    return Searcher(idx, reject=True, reject_params={"gap_max": 0.06, "colour_min": -0.049})


def test_q14_cyclist_in_gym_is_rejected_end_to_end():
    s = _searcher()
    if s is None:
        print("skip: no local index")
        return
    a = s.search_one("Q14", "Show a cyclist riding across the wooden floor of the gym.")
    assert a == {"id": "Q14", "status": "NOT_FOUND"}, a
    assert any("a cyclist" in r for r in s.verdicts["Q14"].reasons)


def test_genuine_matches_survive_the_check_end_to_end():
    s = _searcher()
    if s is None:
        print("skip: no local index")
        return
    # the same object in the right place must still be found
    a = s.search_one("Q03", "Find someone riding a bicycle between parked cars.")
    assert a["status"] == "FOUND" and a["video_id"] == "V2", a
    a = s.search_one("Q17", "Show a light-colored handbag on a black bench beside a seated person wearing a light top.")
    assert a["status"] == "FOUND" and a["video_id"] == "V1", a


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
