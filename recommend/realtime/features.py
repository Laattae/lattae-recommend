"""Realtime per-user features maintained from the interaction stream.

InMemoryFeatureStore keeps an exponentially-decayed tag-affinity per user: each new
interaction decays prior interest and adds the item's tags, so the most recent behavior
dominates (session recency). This is the in-process stand-in for the Flink -> Redis path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from recommend.feed.types import FeedVideo


@dataclass
class RealtimeFeatures:
    recent_tags: dict[str, float] = field(default_factory=dict)
    session_events: int = 0

    def affinity(self, video: FeedVideo) -> float:
        """Summed recent-interest weight for the item's tags (0 if nothing recent)."""
        return sum(self.recent_tags.get(tag.key, 0.0) for tag in video.news_tags)


class RealtimeFeatureStore(Protocol):
    def observe(self, uid: str, feed_id: str, weight: float) -> None: ...
    def user_features(self, uid: str) -> RealtimeFeatures: ...


class InMemoryFeatureStore:
    def __init__(self, catalog: list[FeedVideo], decay: float = 0.8):
        self._catalog = {v.id: v for v in catalog}
        self._decay = decay
        self._state: dict[str, RealtimeFeatures] = {}

    def observe(self, uid: str, feed_id: str, weight: float = 1.0) -> None:
        video = self._catalog.get(feed_id)
        if video is None:
            return
        feats = self._state.setdefault(uid, RealtimeFeatures())
        # Decay existing interest, then add the fresh interaction's tags.
        for key in list(feats.recent_tags):
            feats.recent_tags[key] *= self._decay
        for tag in video.news_tags:
            feats.recent_tags[tag.key] = feats.recent_tags.get(tag.key, 0.0) + weight
        feats.session_events += 1

    def user_features(self, uid: str) -> RealtimeFeatures:
        return self._state.get(uid, RealtimeFeatures())


class RedisFeatureStore:  # pragma: no cover - needs a live Redis + Flink writer
    """Production feature store. 실인프라 연결 필요 (Flink job writes, this reads)."""

    def __init__(self, client, namespace: str = "rt:feat"):
        self._client = client
        self._ns = namespace

    def observe(self, uid: str, feed_id: str, weight: float = 1.0) -> None:
        raise NotImplementedError("Writes come from the Flink job; this adapter is read-only.")

    def user_features(self, uid: str) -> RealtimeFeatures:
        raw = self._client.hgetall(f"{self._ns}:{uid}")
        tags = {k: float(v) for k, v in (raw or {}).items() if k != "_n"}
        return RealtimeFeatures(recent_tags=tags, session_events=int((raw or {}).get("_n", 0)))
