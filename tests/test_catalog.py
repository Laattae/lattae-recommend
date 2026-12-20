"""Server-side catalog: caching/revalidation, failure handling, and ranking without request items."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recommend.catalog import CatalogSource, CatalogUnavailable, FetchResult, parse_catalog
from recommend.main import app

GOLDEN_DIR = Path(__file__).parent / "golden"
FIXTURES = json.loads((GOLDEN_DIR / "fixtures.json").read_text(encoding="utf-8"))
GOLDEN = json.loads((GOLDEN_DIR / "golden.json").read_text(encoding="utf-8"))
CASE = next(c for c in FIXTURES["cases"] if c["name"] == "holdings_direct_indirect_heldtheme")
BODY = json.dumps({"schemaVersion": 1, "items": CASE["items"], "stocks": CASE["stocks"]}).encode()


class FakeFetch:
    def __init__(self, *results):
        self.results = list(results)
        self.calls: list[str | None] = []

    def __call__(self, url, etag):
        self.calls.append(etag)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_parse_catalog_ignores_display_fields_and_hashes_body():
    raw = json.loads(BODY)
    raw["items"][0]["title"] = "표시용 필드는 무시"
    body = json.dumps(raw).encode()
    catalog = parse_catalog(body)
    assert [v.id for v in catalog.items] == [v["id"] for v in CASE["items"]]
    assert len(catalog.version) == 64


def test_parse_catalog_rejects_duplicates_and_bad_shape():
    raw = json.loads(BODY)
    raw["items"].append(raw["items"][0])
    with pytest.raises(ValueError):
        parse_catalog(json.dumps(raw).encode())
    with pytest.raises(ValueError):
        parse_catalog(b'{"items": [{"id": "x"}]}')
    with pytest.raises(ValueError):
        parse_catalog(b"[]")


def test_caches_within_ttl_then_revalidates_with_etag():
    fetch, clock = FakeFetch(FetchResult(200, BODY, '"v1"'), FetchResult(304, etag='"v1"')), Clock()
    source = CatalogSource("http://catalog", ttl_seconds=60, fetch=fetch, clock=clock)
    first = source.get()
    clock.now = 59
    assert source.get() is first
    assert fetch.calls == [None]
    clock.now = 61
    assert source.get() is first  # 304 keeps the same parsed catalog
    assert fetch.calls == [None, '"v1"']


def test_serves_last_good_catalog_when_refresh_fails():
    fetch, clock = FakeFetch(FetchResult(200, BODY), OSError("down"), FetchResult(200, b"not json")), Clock()
    source = CatalogSource("http://catalog", ttl_seconds=10, fetch=fetch, clock=clock)
    first = source.get()
    clock.now = 11
    assert source.get() is first
    clock.now = 15  # failure also waits a TTL before retrying
    assert source.get() is first
    assert len(fetch.calls) == 2
    clock.now = 22
    assert source.get() is first  # invalid body never replaces a good catalog


def test_unavailable_when_never_loaded():
    source = CatalogSource("http://catalog", fetch=FakeFetch(OSError("down")))
    with pytest.raises(CatalogUnavailable):
        source.get()


@pytest.fixture
def server_catalog():
    previous = getattr(app.state, "catalog", None)
    app.state.catalog = CatalogSource("http://catalog", fetch=FakeFetch(FetchResult(200, BODY)))
    yield app.state.catalog
    app.state.catalog = previous


def test_ranks_over_server_catalog_when_items_omitted(server_catalog):
    client = TestClient(app)
    body = {"preferences": CASE["preferences"], "history": CASE.get("history", {}), "options": CASE["options"]}
    response = client.post("/feed/recommendations", json=body)
    assert response.status_code == 200
    payload = response.json()
    expected = GOLDEN["holdings_direct_indirect_heldtheme"]
    assert [i["feedId"] for i in payload["items"]] == [e["feedId"] for e in expected]
    assert payload["catalogVersion"] == server_catalog.get().version


def test_exclude_feed_ids_removes_hidden_items(server_catalog):
    client = TestClient(app)
    hidden = GOLDEN["holdings_direct_indirect_heldtheme"][0]["feedId"]
    body = {"preferences": CASE["preferences"], "options": {**CASE["options"], "excludeFeedIds": [hidden]}}
    response = client.post("/feed/recommendations", json=body)
    assert response.status_code == 200
    assert hidden not in [i["feedId"] for i in response.json()["items"]]


def test_returns_503_when_catalog_cannot_load():
    previous = getattr(app.state, "catalog", None)
    app.state.catalog = CatalogSource("http://catalog", fetch=FakeFetch(OSError("down")))
    try:
        response = TestClient(app).post("/feed/recommendations", json={"options": {}})
        assert response.status_code == 503
    finally:
        app.state.catalog = previous
