"""Build labeled training examples from recommendation runs + feed events.

One example per *exposed* slot (a slot that got an impression) — matching the evaluation
denominator, so training and evaluation see the same universe. Each example carries:
- position (for position-bias correction),
- the outcomes (clicked / viewed / watch_ratio / completed / liked / saved).

to_implicit_feedback() collapses examples into (uid, feed_id, confidence) positives for the
implicit-feedback CF trained in stage 2.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from recommend.eval.records import (
    COMPLETION_THRESHOLD,
    FeedEventRecord,
    RecommendationRunRecord,
)


@dataclass(frozen=True)
class LabeledExample:
    uid: str
    feed_id: str
    recommendation_id: str
    algorithm_version: str
    position: int
    clicked: bool
    viewed: bool
    watch_ratio: float
    completed: bool
    liked: bool
    saved: bool

    @property
    def engaged(self) -> bool:
        return self.clicked or self.viewed or self.liked or self.saved


def build_labels(
    runs: list[RecommendationRunRecord], events: list[FeedEventRecord]
) -> list[LabeledExample]:
    run_by_id = {r.event_id: r for r in runs}
    position_of: dict[tuple[str, str], int] = {}
    uid_of: dict[str, str | None] = {}
    for r in runs:
        uid_of[r.event_id] = r.uid
        for item in r.items:
            position_of[(r.event_id, item.feed_id)] = item.position

    exposed: set[tuple[str, str]] = set()
    for e in events:
        if e.type == "impression" and e.recommendation_id in run_by_id:
            exposed.add((e.recommendation_id, e.feed_id))

    clicked: set[tuple[str, str]] = set()
    liked: set[tuple[str, str]] = set()
    saved: set[tuple[str, str]] = set()
    watch: dict[tuple[str, str], float] = defaultdict(float)
    viewed: set[tuple[str, str]] = set()
    for e in events:
        key = (e.recommendation_id, e.feed_id)
        if key not in exposed:
            continue
        if e.type == "click":
            clicked.add(key)
        elif e.type == "view":
            viewed.add(key)
            watch[key] = max(watch[key], e.watch_ratio or 0.0)
        elif e.type == "like":
            liked.add(key) if e.on else liked.discard(key)
        elif e.type == "save":
            saved.add(key) if e.on else saved.discard(key)

    examples: list[LabeledExample] = []
    for key in sorted(exposed):
        rec_id, feed_id = key
        run = run_by_id[rec_id]
        wr = watch.get(key, 0.0)
        examples.append(
            LabeledExample(
                uid=uid_of.get(rec_id) or "",
                feed_id=feed_id,
                recommendation_id=rec_id,
                algorithm_version=run.algorithm_version,
                position=position_of.get(key, -1),
                clicked=key in clicked,
                viewed=key in viewed,
                watch_ratio=wr,
                completed=wr >= COMPLETION_THRESHOLD,
                liked=key in liked,
                saved=key in saved,
            )
        )
    return examples


def to_implicit_feedback(examples: list[LabeledExample]) -> list[tuple[str, str, float]]:
    """Collapse engaged examples into (uid, feed_id, confidence) positives for CF.

    Confidence rises with stronger signals; non-engaged impressions are omitted (treated as
    unobserved, the standard implicit-feedback assumption)."""
    out: list[tuple[str, str, float]] = []
    for ex in examples:
        if not ex.engaged:
            continue
        confidence = (
            1.0
            + 2.0 * ex.watch_ratio
            + (1.0 if ex.completed else 0.0)
            + (2.0 if ex.liked else 0.0)
            + (3.0 if ex.saved else 0.0)
        )
        out.append((ex.uid, ex.feed_id, confidence))
    return out


def summary(examples: list[LabeledExample]) -> dict[str, int | float]:
    n = len(examples)
    if n == 0:
        return {"examples": 0}
    clicks = sum(1 for e in examples if e.clicked)
    return {
        "examples": n,
        "exposed": n,
        "clicked": clicks,
        "completed": sum(1 for e in examples if e.completed),
        "liked": sum(1 for e in examples if e.liked),
        "saved": sum(1 for e in examples if e.saved),
        "ctr": clicks / n,
        "positives": sum(1 for e in examples if e.engaged),
    }
