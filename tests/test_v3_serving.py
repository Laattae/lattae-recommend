"""v3 serving wiring: pg loader carries uid/preferences, and the startup hook trains + registers
a V3Ranker so A/B v3-bucketed requests actually get reco-ml-v3 (not a v2 fallback)."""

from __future__ import annotations

from fastapi.testclient import TestClient

import recommend.eval.datasets as datasets
import recommend.main as main
from recommend.catalog import Catalog
from recommend.eval.datasets import _map_run
from recommend.eval.simulation import build_scenario
from recommend.feed.types import FeedPreferences
from recommend.main import app, register_v3_ranker


def test_map_run_parses_uid_and_preferences():
    row = {
        "event_id": "r1",
        "algorithm_version": "tag-affinity-v2",
        "session_id": "s1",
        "uid": "user-42",
        "preferences": {"holdings": [{"code": "005930", "weight": 30.0}], "keywords": ["반도체"]},
        "items": [{"feedId": "f1", "position": 0}],
        "metadata": {"latencyMs": 12.0},
    }
    run = _map_run(row)
    assert run.uid == "user-42"
    assert isinstance(run.preferences, FeedPreferences)
    assert "반도체" in run.preferences.keywords
    assert run.items[0].feed_id == "f1"


def test_map_run_without_uid_preferences_still_works():
    # sample fixtures / older queries omit the columns entirely
    row = {
        "event_id": "r1",
        "algorithm_version": "tag-affinity-v2",
        "session_id": None,
        "items": [],
        "metadata": {},
    }
    run = _map_run(row)
    assert run.uid is None
    assert run.preferences is None


class _FakeCatalogSource:
    def __init__(self, scenario):
        self._catalog = Catalog(version="test", items=scenario.catalog, stocks=scenario.stocks)

    def get(self):
        return self._catalog


def _enable_training(monkeypatch, scenario):
    """Enable v3 training and feed it the scenario's logs + catalog (no DB).

    Returns a restore() for app.state.catalog (a Starlette State attr monkeypatch can't undo).
    """
    monkeypatch.setattr(main._settings, "v3_training_enabled", True)
    monkeypatch.setattr(
        datasets, "load_from_postgres",
        lambda dsn: (scenario.history_runs, scenario.history_events),
    )
    prev_catalog = getattr(app.state, "catalog", None)
    app.state.catalog = _FakeCatalogSource(scenario)

    def restore():
        app.state.catalog = prev_catalog
        app.state.v3_ranker = None

    return restore


def test_register_disabled_leaves_ranker_untouched(monkeypatch):
    monkeypatch.setattr(main._settings, "v3_training_enabled", False)
    sentinel = object()
    app.state.v3_ranker = sentinel
    assert register_v3_ranker(app) is False
    assert app.state.v3_ranker is sentinel  # not clobbered
    app.state.v3_ranker = None


def test_register_trains_and_serves_v3(monkeypatch):
    scenario = build_scenario(seed=7)
    restore = _enable_training(monkeypatch, scenario)
    try:
        assert register_v3_ranker(app) is True
        assert app.state.v3_ranker is not None
        # force v3 bucketing; it must now serve reco-ml-v3, not fall back to v2
        uid = scenario.users[0].uid
        body = {
            "items": [], "stocks": [],
            "preferences": {"holdings": [], "keywords": ["반도체"]},
            "history": {},
            "options": {"limit": 5, "uid": uid, "abTest": True, "v3Share": 1.0},
        }
        resp = TestClient(app).post("/feed/recommendations", json=body).json()
        assert resp["assignedVariant"] == "reco-ml-v3"
        assert resp["algorithmVersion"] == "reco-ml-v3"
        assert len(resp["items"]) > 0
    finally:
        restore()


def test_lifespan_registers_on_startup(monkeypatch):
    scenario = build_scenario(seed=11)
    restore = _enable_training(monkeypatch, scenario)
    try:
        with TestClient(app):  # entering the context runs the lifespan startup
            assert app.state.v3_ranker is not None
    finally:
        restore()
