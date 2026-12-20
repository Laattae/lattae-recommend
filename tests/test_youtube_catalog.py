"""Public YouTube candidates must reach the same server ranking used by reels."""

import json

import pytest
from fastapi.testclient import TestClient

from recommend.catalog import CatalogSource, FetchResult, MixedCatalogSource
from recommend.main import app
from tests.test_catalog import BODY, CASE, Clock, FakeFetch

VIDEO = {"id": "youtube-AbCdEfGhI_1", "articleId": "youtube:AbCdEfGhI_1", "provider": "youtube",
         "youtubeVideoId": "AbCdEfGhI_1", "stockCodes": [], "stockTags": [],
         "newsTags": [{"key": "news:금리", "label": "금리", "weight": 1}],
         "durationSeconds": 90, "publishedAt": "2026-12-20T00:00:00Z"}
YOUTUBE = json.dumps({"items": [VIDEO]}).encode()


def source(fetch, clock=None):
    clock = clock or Clock()
    native = CatalogSource("http://native", ttl_seconds=3600, fetch=FakeFetch(FetchResult(200, BODY)), clock=clock)
    return MixedCatalogSource(native, "http://api/api/feed/youtube", ttl_seconds=60, fetch=fetch, clock=clock)


def test_merges_public_youtube_without_replacing_native_candidates():
    mixed = source(FakeFetch(FetchResult(200, YOUTUBE))).get()
    assert {v.id for v in mixed.items} == {v["id"] for v in CASE["items"]} | {VIDEO["id"]}
    assert [stock.code for stock in mixed.stocks] == [stock["code"] for stock in CASE["stocks"]]
    assert len(mixed.version) == 64


def test_ranking_without_request_items_returns_both_providers_and_honors_exclusions():
    previous = app.state.catalog
    app.state.catalog = source(FakeFetch(FetchResult(200, YOUTUBE)))
    try:
        client = TestClient(app)
        response = client.post("/feed/recommendations", json={"options": {"limit": 1000}})
        assert response.status_code == 200
        assert {v["feedId"] for v in response.json()["items"]} == {v["id"] for v in CASE["items"]} | {VIDEO["id"]}
        hidden = client.post("/feed/recommendations", json={"options": {"limit": 1000, "excludeFeedIds": [VIDEO["id"]]}})
        assert VIDEO["id"] not in {v["feedId"] for v in hidden.json()["items"]}
    finally:
        app.state.catalog = previous


def test_caches_youtube_until_ttl_then_removes_no_longer_public_videos():
    fetch, clock = FakeFetch(FetchResult(200, YOUTUBE), FetchResult(200, b'{"items":[]}')), Clock()
    catalog = source(fetch, clock)
    first = catalog.get()
    clock.now = 59
    assert VIDEO["id"] in {v.id for v in catalog.get().items}
    assert len(fetch.calls) == 1
    clock.now = 60
    second = catalog.get()
    assert VIDEO["id"] not in {v.id for v in second.items}
    assert second.version != first.version


def test_youtube_failure_drops_stale_external_items_and_keeps_native_ranking():
    clock = Clock()
    fetch = FakeFetch(FetchResult(200, YOUTUBE), OSError("down"))
    catalog = source(fetch, clock)
    assert VIDEO["id"] in {v.id for v in catalog.get().items}
    clock.now = 61
    assert {v.id for v in catalog.get().items} == {v["id"] for v in CASE["items"]}
    clock.now = 62
    catalog.get()
    assert len(fetch.calls) == 2  # failed reads wait a TTL instead of retrying each request


@pytest.mark.parametrize("change", [{"provider": "lattae"}, {"id": "other"}, {"youtubeVideoId": "bad"}, {"articleId": "other"}])
def test_rejects_wrong_provider_and_mismatched_identity(change):
    invalid = json.dumps({"items": [{**VIDEO, **change}]}).encode()
    result = source(FakeFetch(FetchResult(200, invalid))).get()
    assert {v.id for v in result.items} == {v["id"] for v in CASE["items"]}
