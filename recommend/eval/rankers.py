"""Ranker adapters for the simulation: build ``rank_fn(user) -> [feed_id]`` closures.

Keeps simulate_eval() ranker-agnostic. v2 is the ported heuristic; v3 is added once the
CF pipeline exists (stage 2) and is imported lazily so the harness still runs with v2 only.
"""

from __future__ import annotations

from recommend.feed.ranking import recommend


def make_v2_ranker(scenario, k: int):
    """tag-affinity-v2: the ported heuristic ranker over the full catalog, excluding items
    the user already interacted with (so we rank *new* items, as production does)."""

    def rank(user):
        ranked = recommend(
            scenario.catalog,
            scenario.stocks,
            user.preferences,
            user.history,
            now=scenario.now,
            exclude=set(user.history.keys()),
            limit=k,
        )
        return [row.video.id for row in ranked]

    return rank


def make_v3_ranker(scenario, k: int):
    """reco-ml-v3: CF candidates + learned ranker. Lazy import so stage 0/1 work without it.

    Returns None if the v3 pipeline is not available yet."""
    try:
        from recommend.pipeline.v3 import build_v3_ranker
    except ImportError:
        return None
    return build_v3_ranker(scenario, k)
