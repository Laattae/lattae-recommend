"""Golden parity tests: the Python port must reproduce the real lattae-app ranking.ts.

Golden fixtures (tests/golden/*.json) are produced by gen_golden.mjs running the actual
TypeScript ranker. These tests need no Node — they just assert the Python port matches.
Regenerate golden with:  node --experimental-strip-types tests/golden/gen_golden.mjs
"""

import json
from pathlib import Path

import pytest

from recommend.feed.ranking import recommend, update_reaction
from recommend.feed.types import (
    history_from_dict,
    preferences_from_dict,
    stock_from_dict,
    video_from_dict,
)

GOLDEN_DIR = Path(__file__).parent / "golden"
SCORE_TOLERANCE = 1e-9


def _load(name: str) -> dict:
    return json.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


FIXTURES = _load("fixtures.json")
GOLDEN = _load("golden.json")
REACTIONS = _load("reactions.json")
GOLDEN_REACTIONS = _load("golden_reactions.json")

RECOMMEND_CASES = [c["name"] for c in FIXTURES["cases"]]
REACTION_CASES = [c["name"] for c in REACTIONS["cases"]]


def _run_case(case: dict) -> list:
    items = [video_from_dict(v) for v in case["items"]]
    by_id = {v.id: v for v in items}
    opts = case["options"]
    recent = [by_id[i] for i in (opts.get("recent") or []) if i in by_id]
    return recommend(
        items,
        [stock_from_dict(s) for s in case["stocks"]],
        preferences_from_dict(case["preferences"]),
        history_from_dict(case.get("history") or {}),
        now=opts["now"],
        exclude=set(opts.get("exclude") or []),
        limit=opts.get("limit"),
        offset=opts.get("offset", 0),
        recent=recent,
    )


@pytest.mark.parametrize("name", RECOMMEND_CASES)
def test_recommend_matches_golden(name):
    case = next(c for c in FIXTURES["cases"] if c["name"] == name)
    result = _run_case(case)
    expected = GOLDEN[name]

    assert len(result) == len(expected), f"{name}: length mismatch"
    for i, (got, want) in enumerate(zip(result, expected)):
        assert got.video.id == want["feedId"], f"{name}[{i}]: feedId/order mismatch"
        assert got.video.article_id == want["articleId"], f"{name}[{i}]: articleId mismatch"
        assert got.reasons == want["reasons"], f"{name}[{i}]: reasons mismatch"
        assert got.exploration == want["exploration"], f"{name}[{i}]: exploration mismatch"
        assert got.score == pytest.approx(want["score"], abs=SCORE_TOLERANCE), (
            f"{name}[{i}]: score {got.score} != {want['score']}"
        )


@pytest.mark.parametrize("name", REACTION_CASES)
def test_update_reaction_matches_golden(name):
    case = next(c for c in REACTIONS["cases"] if c["name"] == name)
    previous = history_from_dict({"x": case["previous"]})["x"] if case["previous"] else None
    result = update_reaction(previous, video_from_dict(case["video"]), case["action"], case["now"])
    want = GOLDEN_REACTIONS[name]

    assert result.seen_at == want["seenAt"], f"{name}: seenAt"
    assert result.watch_ratio == pytest.approx(want["watchRatio"]), f"{name}: watchRatio"
    assert result.skipped == want["skipped"], f"{name}: skipped"
    assert result.liked == want["liked"], f"{name}: liked"
    assert result.saved == want["saved"], f"{name}: saved"
    assert result.updated_at == want["updatedAt"], f"{name}: updatedAt"
