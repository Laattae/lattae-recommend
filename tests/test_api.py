"""HTTP-level tests: the /feed/recommendations endpoint serves the ported ranker."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from recommend.main import app

client = TestClient(app)
GOLDEN_DIR = Path(__file__).parent / "golden"
FIXTURES = json.loads((GOLDEN_DIR / "fixtures.json").read_text(encoding="utf-8"))
GOLDEN = json.loads((GOLDEN_DIR / "golden.json").read_text(encoding="utf-8"))


def _request_body(case: dict) -> dict:
    return {
        "items": case["items"],
        "stocks": case["stocks"],
        "preferences": case["preferences"],
        "history": case.get("history", {}),
        "options": case["options"],
    }


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_endpoint_matches_golden():
    case = next(c for c in FIXTURES["cases"] if c["name"] == "holdings_direct_indirect_heldtheme")
    response = client.post("/feed/recommendations", json=_request_body(case))
    assert response.status_code == 200
    body = response.json()
    assert body["algorithmVersion"] == "tag-affinity-v2"

    expected = GOLDEN["holdings_direct_indirect_heldtheme"]
    assert [i["feedId"] for i in body["items"]] == [e["feedId"] for e in expected]
    assert [i["position"] for i in body["items"]] == list(range(len(expected)))
    assert body["items"][0]["reasons"] == ["보유 종목 관련 뉴스"]


def test_endpoint_empty_when_all_excluded():
    case = next(c for c in FIXTURES["cases"] if c["name"] == "exclude_all_empty")
    response = client.post("/feed/recommendations", json=_request_body(case))
    assert response.status_code == 200
    assert response.json()["items"] == []
