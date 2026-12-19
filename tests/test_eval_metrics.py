"""Tests for the eval harness: metric computation + simulation determinism."""

import pytest

from recommend.eval.datasets import sample_logs
from recommend.eval.metrics import evaluate, format_table
from recommend.eval.rankers import make_v2_ranker
from recommend.eval.simulation import build_scenario, simulate_eval


def test_metrics_impression_based_denominator():
    runs, events, catalog_size = sample_logs()
    m = evaluate(runs, events, catalog_size)["tag-affinity-v2"]

    # f1,f2,f3 exposed (impression); f4 recommended but never exposed.
    assert m.exposed_items == 3
    assert m.recommended_items == 4
    # f1 & f2 clicked; f4's click has no impression so is ignored.
    assert m.clicked_items == 2
    assert m.ctr == pytest.approx(2 / 3)
    # Only f1 (0.9) completes; f2 (0.3) does not.
    assert m.completed_items == 1
    assert m.completion_rate == pytest.approx(1 / 3)
    assert m.liked_items == 1
    assert m.avg_watch_ratio == pytest.approx((0.9 + 0.3) / 2)
    assert m.coverage == pytest.approx(4 / 10)
    assert m.p95_latency_ms == pytest.approx(12.0)


def test_empty_inputs_are_safe():
    assert evaluate([], []) == {}


def test_simulation_is_deterministic():
    scenario = build_scenario(seed=7)
    rank = make_v2_ranker(scenario, 10)
    r1, e1 = simulate_eval(rank, "tag-affinity-v2", scenario, k=10, seed=101)
    r2, e2 = simulate_eval(rank, "tag-affinity-v2", scenario, k=10, seed=101)
    assert [x.items for x in r1] == [x.items for x in r2]
    assert len(e1) == len(e2)


def test_v2_baseline_produces_sane_metrics():
    scenario = build_scenario(seed=7)
    runs, events = simulate_eval(make_v2_ranker(scenario, 10), "tag-affinity-v2", scenario, k=10)
    m = evaluate(runs, events, catalog_size=len(scenario.catalog))["tag-affinity-v2"]
    assert m.runs == len(scenario.users)
    assert 0.0 <= m.ctr <= 1.0
    assert 0.0 <= m.completion_rate <= 1.0
    assert m.exposed_items > 0
    assert m.p95_latency_ms > 0
    # format_table should render without error and include the algo name.
    assert "tag-affinity-v2" in format_table({"tag-affinity-v2": m})
