"""Tests for A/B assignment and the API's v2/v3 branching + graceful fallback."""

from fastapi.testclient import TestClient

from recommend.eval.simulation import build_scenario
from recommend.experiment import V2, V3, assign_variant
from recommend.main import app
from recommend.pipeline.v3 import V3Ranker

client = TestClient(app)


def test_assignment_is_sticky_and_split():
    # Same uid -> same variant, deterministically.
    assert assign_variant("user-1", 0.5) == assign_variant("user-1", 0.5)
    # Shares of 0 and 1 are degenerate.
    assert assign_variant("x", 0.0) == V2
    assert assign_variant("x", 1.0) == V3
    # Roughly half land in v3 over many users.
    v3 = sum(assign_variant(f"u{i}", 0.5) == V3 for i in range(2000))
    assert 800 < v3 < 1200


def _body(case, **opts):
    body = {
        "items": case["items"],
        "stocks": case["stocks"],
        "preferences": case["preferences"],
        "history": case.get("history", {}),
        "options": {**case["options"], **opts},
    }
    return body


def test_api_defaults_to_v2():
    scenario = build_scenario(seed=7)
    case = {
        "items": [{"id": v.id, "articleId": v.article_id, "publishedAt": v.published_at,
                   "stockCodes": [], "stockTags": [],
                   "newsTags": [{"key": t.key, "label": t.label, "weight": t.weight} for t in v.news_tags]}
                  for v in scenario.catalog[:10]],
        "stocks": [], "preferences": {"holdings": [], "keywords": ["반도체"]},
        "history": {}, "options": {"now": scenario.now, "limit": 5},
    }
    resp = client.post("/feed/recommendations", json=case).json()
    assert resp["algorithmVersion"] == V2
    assert resp["assignedVariant"] == V2
    assert len(resp["items"]) == 5


def test_api_falls_back_to_v2_when_v3_not_loaded():
    # abTest on, but no v3 model registered -> served v2, but assignment may be v3 (honest).
    scenario = build_scenario(seed=7)
    app.state.v3_ranker = None
    case = {
        "items": [{"id": v.id, "articleId": v.article_id, "publishedAt": v.published_at,
                   "stockCodes": [], "stockTags": [],
                   "newsTags": [{"key": t.key, "label": t.label, "weight": t.weight} for t in v.news_tags]}
                  for v in scenario.catalog[:10]],
        "stocks": [], "preferences": {"holdings": [], "keywords": ["반도체"]},
        "history": {}, "options": {"now": scenario.now, "limit": 5, "uid": "u000", "abTest": True, "v3Share": 1.0},
    }
    resp = client.post("/feed/recommendations", json=case).json()
    assert resp["assignedVariant"] == V3  # assigned
    assert resp["algorithmVersion"] == V2  # but served v2 (fallback)


def test_api_serves_v3_when_model_loaded():
    scenario = build_scenario(seed=7)
    ranker = V3Ranker(
        scenario.catalog, scenario.stocks, scenario.history_runs, scenario.history_events, scenario.now
    )
    app.state.v3_ranker = ranker
    try:
        user = scenario.users[0]
        case = {
            "items": [],  # v3 uses its own indexed catalog, not the request items
            "stocks": [],
            "preferences": {"holdings": [], "keywords": list(user.preferences.keywords)},
            "history": {fid: {} for fid in user.history},
            "options": {"now": scenario.now, "limit": 5, "uid": user.uid, "abTest": True, "v3Share": 1.0},
        }
        resp = client.post("/feed/recommendations", json=case).json()
        assert resp["algorithmVersion"] == V3
        assert len(resp["items"]) == 5
        assert all(item["reasons"] for item in resp["items"])
    finally:
        app.state.v3_ranker = None
