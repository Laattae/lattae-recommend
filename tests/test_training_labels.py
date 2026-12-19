"""Tests for the P2-b training-data pipeline."""

from recommend.eval.datasets import sample_logs
from recommend.eval.simulation import build_scenario
from recommend.training.labels import build_labels, summary, to_implicit_feedback


def test_build_labels_from_sample():
    runs, events, _ = sample_logs()
    examples = build_labels(runs, events)

    # f1,f2,f3 exposed; f4 not exposed -> excluded.
    assert {e.feed_id for e in examples} == {"f1", "f2", "f3"}
    by_feed = {e.feed_id: e for e in examples}

    assert by_feed["f1"].position == 0
    assert by_feed["f1"].clicked and by_feed["f1"].completed and by_feed["f1"].liked
    assert by_feed["f2"].clicked and not by_feed["f2"].completed  # watch 0.3
    assert not by_feed["f3"].clicked and not by_feed["f3"].engaged  # impression only


def test_positions_are_carried_through():
    runs, events, _ = sample_logs()
    examples = build_labels(runs, events)
    assert all(e.position >= 0 for e in examples)  # needed for position-bias correction


def test_implicit_feedback_only_positives_with_confidence():
    runs, events, _ = sample_logs()
    fb = to_implicit_feedback(build_labels(runs, events))
    feeds = {feed for _, feed, _ in fb}
    assert feeds == {"f1", "f2"}  # f3 not engaged
    conf = {feed: c for _, feed, c in fb}
    assert conf["f1"] > conf["f2"]  # liked+completed outweighs a short view


def test_pipeline_on_scenario_history():
    scenario = build_scenario(seed=7)
    examples = build_labels(scenario.history_runs, scenario.history_events)
    stats = summary(examples)
    assert stats["examples"] > 0
    assert 0.0 <= stats["ctr"] <= 1.0
    assert stats["positives"] > 0
    assert len(to_implicit_feedback(examples)) == stats["positives"]
