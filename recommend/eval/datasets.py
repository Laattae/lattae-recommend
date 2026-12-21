"""Dataset sources for the eval harness: real Postgres logs, or small sample fixtures.

- load_from_postgres(): reads lattae-api V5 tables (feed_recommendation + feed_event) into
  the normalized records in records.py. Implemented but NOT exercised here (needs a live DB
  — marked "실인프라 연결 필요"). The row->record mapping is kept unit-testable via _map_*.
- sample_logs(): a tiny hand-built dataset with known-good metrics, for testing metrics.evaluate().
"""

from __future__ import annotations

from recommend.eval.records import FeedEventRecord, RecommendationRunRecord, RunItem


def sample_logs() -> tuple[list[RecommendationRunRecord], list[FeedEventRecord], int]:
    """Deterministic micro-dataset. One run, 4 recommended slots, known outcomes:
    exposed=3 (one item never got an impression), clicks=2, completion=1, like=1.
    """
    runs = [
        RecommendationRunRecord(
            event_id="r1",
            algorithm_version="tag-affinity-v2",
            items=[RunItem("f1", 0), RunItem("f2", 1), RunItem("f3", 2), RunItem("f4", 3)],
            latency_ms=12.0,
        )
    ]
    events = [
        FeedEventRecord("r1", "f1", "player", "impression"),
        FeedEventRecord("r1", "f1", "player", "click"),
        FeedEventRecord("r1", "f1", "player", "view", watch_ratio=0.9),  # completion
        FeedEventRecord("r1", "f1", "player", "like", on=True),
        FeedEventRecord("r1", "f2", "player", "impression"),
        FeedEventRecord("r1", "f2", "player", "click"),
        FeedEventRecord("r1", "f2", "player", "view", watch_ratio=0.3),  # not completion
        FeedEventRecord("r1", "f3", "player", "impression"),  # exposed, no action
        # f4 recommended but never exposed -> action below must NOT count
        FeedEventRecord("r1", "f4", "player", "click"),
    ]
    catalog_size = 10
    return runs, events, catalog_size


def load_from_postgres(dsn: str):
    """Read feed_recommendation + feed_event (lattae-api V4/V5 schema) into normalized records.

    Column names match the real migrations:
    - feed_recommendation(event_id, algorithm_version, session_id, items jsonb, metadata jsonb)
    - feed_event(recommendation_id, feed_id, source, type, watched_seconds, duration_seconds, is_on)
      watch_ratio is DERIVED as watched_seconds/duration_seconds (there is no watch_ratio column),
      matching the client's updateReaction() math.
    """
    from sqlalchemy import text

    from recommend.db import make_engine

    engine = make_engine(dsn)
    runs: list[RecommendationRunRecord] = []
    events: list[FeedEventRecord] = []
    with engine.connect() as conn:
        for row in conn.execute(text(
            "SELECT event_id, algorithm_version, session_id, uid, preferences, items, metadata "
            "FROM feed_recommendation"
        )).mappings():
            runs.append(_map_run(row))
        for row in conn.execute(text(
            "SELECT recommendation_id, feed_id, source, type, watched_seconds, duration_seconds, is_on "
            "FROM feed_event WHERE recommendation_id IS NOT NULL"
        )).mappings():
            events.append(_map_event(row))
    return runs, events


def _as_obj(value):
    """feed_* JSONB columns come back as parsed objects (psycopg) or str (fallback)."""
    import json

    if isinstance(value, (str, bytes)):
        return json.loads(value)
    return value


def _map_run(row) -> RecommendationRunRecord:
    items = [RunItem(it["feedId"], it["position"]) for it in (_as_obj(row["items"]) or [])]
    meta = _as_obj(row["metadata"]) or {}
    # uid + preferences are needed by v3 training (per-user CF, tag_affinity feature). They are
    # optional in the row mapping so sample fixtures / older queries without them still work.
    uid = row["uid"] if "uid" in row.keys() and row["uid"] is not None else None
    preferences = None
    if "preferences" in row.keys() and row["preferences"] is not None:
        from recommend.feed.types import preferences_from_dict

        prefs_obj = _as_obj(row["preferences"])
        if isinstance(prefs_obj, dict):
            preferences = preferences_from_dict(prefs_obj)
    return RecommendationRunRecord(
        event_id=str(row["event_id"]),
        algorithm_version=row["algorithm_version"],
        items=items,
        session_id=str(row["session_id"]) if row["session_id"] else None,
        uid=str(uid) if uid is not None else None,
        preferences=preferences,
        latency_ms=meta.get("latencyMs"),
    )


def _map_event(row) -> FeedEventRecord:
    watch_ratio = None
    if row["type"] == "view" and row["watched_seconds"] is not None:
        duration = row["duration_seconds"] or 1.0
        watch_ratio = min(1.0, row["watched_seconds"] / max(1.0, duration))
    return FeedEventRecord(
        recommendation_id=str(row["recommendation_id"]),
        feed_id=row["feed_id"],
        source=row["source"],
        type=row["type"],
        watch_ratio=watch_ratio,
        on=bool(row["is_on"]) if row["is_on"] is not None else True,
    )
