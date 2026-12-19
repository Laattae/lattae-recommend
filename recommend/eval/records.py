"""In-memory record shapes for evaluation, mirroring lattae-api's V5 schema semantics.

These are the normalized inputs to metrics.evaluate(). They can be produced by:
- datasets.load_from_postgres(): real feed_recommendation + feed_event rows (needs DB).
- simulation.simulate_eval(): an offline simulation (no infra needed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# A "view" with watch_ratio at or above this counts as a completion.
COMPLETION_THRESHOLD = 0.8

# Event types, mirroring lattae-app FeedAction + impression/click telemetry.
EVENT_TYPES = frozenset({"impression", "click", "view", "like", "save"})


@dataclass(frozen=True)
class RunItem:
    feed_id: str
    position: int


@dataclass(frozen=True)
class RecommendationRunRecord:
    """One recommendation decision (one feed_recommendation row)."""

    event_id: str  # recommendation_id; links feed_event.recommendation_id back here
    algorithm_version: str
    items: list[RunItem] = field(default_factory=list)
    session_id: str | None = None
    uid: str | None = None
    latency_ms: float | None = None
    # Input preferences captured at decision time (feed_recommendation.preferences in V5);
    # used by v3 LTR training to reconstruct features. Opaque to metrics.
    preferences: object | None = None


@dataclass(frozen=True)
class FeedEventRecord:
    """One user action tied to a recommendation slot (one feed_event row)."""

    recommendation_id: str
    feed_id: str
    source: str  # 'grid' | 'player'
    type: str  # one of EVENT_TYPES
    watch_ratio: float | None = None  # for type == 'view'
    on: bool = True  # for type in {'like','save'}; False means toggled off
    uid: str | None = None
