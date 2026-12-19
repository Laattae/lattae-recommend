"""Tests for realtime features (P3-b) and explanation generation."""

from recommend.explain.reasons import ExplainSignals, OllamaExplainer, TemplatedExplainer
from recommend.feed.types import FeedPreferences, FeedTag, FeedVideo
from recommend.realtime.features import InMemoryFeatureStore


def _video(fid, tag):
    return FeedVideo(id=fid, article_id="a" + fid, news_tags=[FeedTag(key=tag, label=tag, weight=1.0)])


def test_realtime_recency_decays_old_interest():
    catalog = [_video("f1", "반도체"), _video("f2", "바이오")]
    store = InMemoryFeatureStore(catalog, decay=0.5)
    store.observe("u1", "f1")  # older interest in 반도체
    store.observe("u1", "f2")  # newer interest in 바이오 (decays 반도체)
    feats = store.user_features("u1")
    assert feats.session_events == 2
    assert feats.recent_tags["바이오"] > feats.recent_tags["반도체"]  # recency dominates


def test_realtime_affinity_matches_item_tags():
    catalog = [_video("f1", "게임")]
    store = InMemoryFeatureStore(catalog)
    store.observe("u1", "f1")
    assert store.user_features("u1").affinity(catalog[0]) > 0
    # Unknown user has no affinity.
    assert store.user_features("ghost").affinity(catalog[0]) == 0.0


def test_templated_explainer_reasons():
    ex = TemplatedExplainer()
    assert ex.explain(ExplainSignals(exploration=True)) == ["새로운 주제 둘러보기"]
    assert ex.explain(ExplainSignals()) == ["새로운 뉴스"]
    reasons = ex.explain(ExplainSignals(tag_match="반도체", cf_affinity=0.9, freshness=0.9))
    assert any("반도체" in r for r in reasons)
    assert any("비슷한 취향" in r for r in reasons)
    assert any("최신" in r for r in reasons)


def test_ollama_explainer_falls_back_without_client():
    ex = OllamaExplainer(client=None)
    assert ex.explain(ExplainSignals(tag_match="바이오")) == TemplatedExplainer().explain(
        ExplainSignals(tag_match="바이오")
    )


def test_v3_rank_with_reasons_and_realtime():
    from recommend.eval.simulation import build_scenario
    from recommend.pipeline.v3 import V3Ranker

    scenario = build_scenario(seed=7)
    store = InMemoryFeatureStore(scenario.catalog)
    # Simulate a live session: user just interacted with some items.
    user = scenario.users[0]
    for fid in list(user.history)[:3]:
        store.observe(user.uid, fid)
    ranker = V3Ranker(
        scenario.catalog, scenario.stocks, scenario.history_runs, scenario.history_events,
        scenario.now, realtime=store,
    )
    out = ranker.rank_with_reasons(user.preferences, user.history, user.uid, 5)
    assert len(out) == 5
    assert all(isinstance(reasons, list) and reasons for _, reasons in out)
