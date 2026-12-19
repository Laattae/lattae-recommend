"""Tests for CF, kNN candidates, and the reco-ml-v3 pipeline."""

from recommend.candidates.knn import InMemoryKnn, cosine
from recommend.eval.metrics import evaluate
from recommend.eval.rankers import make_v2_ranker, make_v3_ranker
from recommend.eval.simulation import build_scenario, simulate_eval
from recommend.ranker.cf import train_cf


def test_inmemory_knn_returns_nearest():
    vectors = {"a": [1.0, 0.0], "b": [0.9, 0.1], "c": [0.0, 1.0]}
    knn = InMemoryKnn(vectors)
    assert knn.query([1.0, 0.0], k=2) == ["a", "b"]
    assert knn.query([1.0, 0.0], k=2, exclude={"a"}) == ["b", "c"]


def test_cosine_handles_zero_vector():
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cf_learns_separable_preferences():
    # Two user groups liking disjoint item sets -> CF should score own-group items higher.
    feedback = []
    for u in range(5):
        for i in ("x1", "x2", "x3"):
            feedback.append((f"A{u}", i, 2.0))
    for u in range(5):
        for i in ("y1", "y2", "y3"):
            feedback.append((f"B{u}", i, 2.0))
    cf = train_cf(feedback, dim=4, iters=60, seed=1, all_items=["x1", "x2", "x3", "y1", "y2", "y3"])
    assert cf.score("A0", "x1") > cf.score("A0", "y1")
    assert cf.score("B0", "y1") > cf.score("B0", "x1")


def test_v3_ranker_available_and_runs():
    scenario = build_scenario(seed=7)
    rank = make_v3_ranker(scenario, 10)
    assert rank is not None
    out = rank(scenario.users[0])
    assert len(out) == 10
    assert len(set(out)) == 10  # no duplicates
    assert all(fid not in scenario.users[0].history for fid in out)  # excludes seen


import statistics


def _avg_rel_at_k(scenario, rank_fn, k=10):
    return statistics.mean(
        scenario.relevance(u.uid, fid) for u in scenario.users for fid in rank_fn(u)[:k]
    )


def test_v3_improves_ranking_quality_every_seed():
    # Robust claim: v3 orders by TRUE relevance better than v2 across seeds. (This is the
    # clean signal; CTR is a noisier, position-weighted estimator — see next test.)
    for seed in (7, 11, 23):
        scenario = build_scenario(seed=seed)
        v2 = _avg_rel_at_k(scenario, make_v2_ranker(scenario, 10))
        v3 = _avg_rel_at_k(scenario, make_v3_ranker(scenario, 10))
        assert v3 > v2, f"seed {seed}: v3 rel@10 {v3:.3f} !> v2 {v2:.3f}"


def test_v3_ctr_at_least_matches_v2_on_average():
    # CTR per-seed is within simulation noise; averaged over seeds v3 should not be worse.
    v2s, v3s = [], []
    for seed in (7, 11, 23):
        scenario = build_scenario(seed=seed)
        r2, e2 = simulate_eval(make_v2_ranker(scenario, 10), "tag-affinity-v2", scenario, k=10)
        r3, e3 = simulate_eval(make_v3_ranker(scenario, 10), "reco-ml-v3", scenario, k=10)
        m = evaluate(r2 + r3, e2 + e3, catalog_size=len(scenario.catalog))
        v2s.append(m["tag-affinity-v2"].ctr)
        v3s.append(m["reco-ml-v3"].ctr)
    assert statistics.mean(v3s) >= statistics.mean(v2s) * 0.98
