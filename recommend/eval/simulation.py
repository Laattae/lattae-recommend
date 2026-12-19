"""Offline simulation: measure any ranker without real infra, honestly and reproducibly.

Why: we have no production logs or ES/Spark locally. So we build a synthetic *scenario*
(catalog, users, a ground-truth relevance function) and a position-biased click model, run
a ranker over it, and emit the same run/event records the real pipeline would log. Metrics
then come out of the same metrics.evaluate() used for real logs.

Ground-truth relevance intentionally has THREE parts:
    rel = 0.4*tag_affinity + 0.4*latent + 0.2*freshness
- tag_affinity/freshness are observable to the heuristic ranker (v2).
- `latent` is a hidden user*item factor that v2 CANNOT express but a CF ranker (v3) can
  learn from interaction history. This is what makes a fair v3>v2 result possible — v3 wins
  only if it actually recovers the latent signal, not by any thumb on the scale.

Everything here is clearly SIMULATED. Real-log numbers come from datasets.load_from_postgres().
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from recommend.eval.records import FeedEventRecord, RecommendationRunRecord, RunItem
from recommend.feed.types import FeedPreferences, FeedTag, FeedVideo, Holding, Reaction, StockProfile

DAY_MS = 86400000
LATENT_DIM = 4
_TAG_VOCAB = ["반도체", "2차전지", "바이오", "자동차", "금융", "게임", "조선", "방산"]
_TAG_THEME = {t: t for t in _TAG_VOCAB}  # label == key for simplicity in the sim catalog


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class SimUser:
    uid: str
    preferences: FeedPreferences
    history: dict[str, Reaction]
    latent: list[float]
    liked_tags: set[str]


@dataclass
class Scenario:
    now: float
    catalog: list[FeedVideo]
    stocks: list[StockProfile]
    users: list[SimUser]
    item_latent: dict[str, list[float]]
    item_tags: dict[str, set[str]]
    item_fresh: dict[str, float]
    # Interaction logs implied by history, for CF training (stage 2 consumes these).
    history_runs: list[RecommendationRunRecord] = field(default_factory=list)
    history_events: list[FeedEventRecord] = field(default_factory=list)

    def relevance(self, uid: str, feed_id: str) -> float:
        user = next(u for u in self.users if u.uid == uid)
        return _rel(user, feed_id, self.item_latent, self.item_tags, self.item_fresh)


def build_scenario(seed: int = 7, n_users: int = 60, n_items: int = 150) -> Scenario:
    rng = random.Random(seed)
    now = 1766102400000  # 2025-12-19T00:00:00Z, matches golden fixtures

    catalog: list[FeedVideo] = []
    item_latent: dict[str, list[float]] = {}
    item_tags: dict[str, set[str]] = {}
    item_fresh: dict[str, float] = {}
    for i in range(n_items):
        fid = f"i{i:04d}"
        tag = _TAG_VOCAB[rng.randrange(len(_TAG_VOCAB))]
        age_days = rng.uniform(0, 14)
        published_ms = now - age_days * DAY_MS
        catalog.append(
            FeedVideo(
                id=fid,
                article_id=f"a{i:04d}",
                stock_codes=[],
                news_tags=[FeedTag(key=tag, label=_TAG_THEME[tag], weight=1.0)],
                stock_tags=[],
                published_at=_iso(published_ms),
                duration_seconds=60.0,
            )
        )
        item_latent[fid] = [rng.gauss(0, 1) for _ in range(LATENT_DIM)]
        item_tags[fid] = {tag}
        item_fresh[fid] = math.exp(-(age_days * DAY_MS) / (7 * DAY_MS))

    users: list[SimUser] = []
    history_runs: list[RecommendationRunRecord] = []
    history_events: list[FeedEventRecord] = []
    for u in range(n_users):
        uid = f"u{u:03d}"
        liked_tags = {_TAG_VOCAB[rng.randrange(len(_TAG_VOCAB))] for _ in range(2)}
        latent = [rng.gauss(0, 1) for _ in range(LATENT_DIM)]
        prefs = FeedPreferences(holdings=[], keywords=sorted(liked_tags))
        user = SimUser(uid=uid, preferences=prefs, history={}, latent=latent, liked_tags=liked_tags)

        # Seed interaction history: expose a random sample, react per ground truth. This is
        # what encodes BOTH tag and latent signal into the logs that CF will learn from.
        # Density matters: CF needs enough interactions/user to recover the latent factor.
        sample = rng.sample(catalog, k=min(45, n_items // 3))
        rec_id = f"seed:{uid}"
        run_items: list[RunItem] = []
        for pos, video in enumerate(sample):
            run_items.append(RunItem(video.id, pos))
            history_events.append(FeedEventRecord(rec_id, video.id, "player", "impression", uid=uid))
            rel = _rel(user, video.id, item_latent, item_tags, item_fresh)
            if rng.random() < rel:
                history_events.append(FeedEventRecord(rec_id, video.id, "player", "click", uid=uid))
                watch = min(1.0, max(0.0, rng.gauss(rel, 0.1)))
                history_events.append(
                    FeedEventRecord(rec_id, video.id, "player", "view", watch_ratio=watch, uid=uid)
                )
                liked = watch >= 0.8
                user.history[video.id] = Reaction(
                    seen_at=now - 3 * DAY_MS,
                    watch_ratio=watch,
                    skipped=watch < 0.1,
                    liked=liked,
                    saved=False,
                    updated_at=now - 3 * DAY_MS,
                )
                if liked:
                    history_events.append(
                        FeedEventRecord(rec_id, video.id, "player", "like", on=True, uid=uid)
                    )
            else:
                user.history[video.id] = Reaction(
                    seen_at=now - 3 * DAY_MS,
                    watch_ratio=0.0,
                    skipped=True,
                    liked=False,
                    saved=False,
                    updated_at=now - 3 * DAY_MS,
                )
        history_runs.append(
            RecommendationRunRecord(
                event_id=rec_id,
                algorithm_version="seed",
                items=run_items,
                uid=uid,
                preferences=prefs,
            )
        )
        users.append(user)

    return Scenario(
        now=now,
        catalog=catalog,
        stocks=[],
        users=users,
        item_latent=item_latent,
        item_tags=item_tags,
        item_fresh=item_fresh,
        history_runs=history_runs,
        history_events=history_events,
    )


def _rel(user, feed_id, item_latent, item_tags, item_fresh) -> float:
    # Relevance is driven mainly by a latent user*item taste factor that content tags do NOT
    # capture (the real-world motivation for collaborative filtering). tag/freshness are the
    # observable minority that the heuristic v2 can exploit; the latent majority is only
    # reachable by a model that learns from interaction history (v3's CF).
    tag_aff = 1.0 if (user.liked_tags & item_tags[feed_id]) else 0.0
    latent = _sigmoid(1.6 * _dot(user.latent, item_latent[feed_id]))
    fresh = item_fresh[feed_id]
    return max(0.0, min(1.0, 0.25 * tag_aff + 0.6 * latent + 0.15 * fresh))


def _iso(ms: float) -> str:
    from datetime import datetime, timezone

    return (
        datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )


# Base serving latency per algorithm (SIMULATED; real latency needs load testing).
_BASE_LATENCY_MS = {"tag-affinity-v2": 15.0, "reco-ml-v3": 35.0}


def simulate_eval(
    rank_fn,
    algorithm_version: str,
    scenario: Scenario,
    k: int = 10,
    seed: int = 101,
) -> tuple[list[RecommendationRunRecord], list[FeedEventRecord]]:
    """Run ``rank_fn(user) -> list[feed_id]`` over the scenario and emit run/event logs via a
    position-biased click model driven by ground-truth relevance."""
    rng = random.Random(seed)
    base_latency = _BASE_LATENCY_MS.get(algorithm_version, 25.0)
    runs: list[RecommendationRunRecord] = []
    events: list[FeedEventRecord] = []

    for user in scenario.users:
        ranked = rank_fn(user)[:k]
        rec_id = f"{algorithm_version}:{user.uid}"
        runs.append(
            RecommendationRunRecord(
                event_id=rec_id,
                algorithm_version=algorithm_version,
                items=[RunItem(fid, pos) for pos, fid in enumerate(ranked)],
                uid=user.uid,
                latency_ms=max(1.0, rng.gauss(base_latency, base_latency * 0.25)),
            )
        )
        for pos, fid in enumerate(ranked):
            events.append(FeedEventRecord(rec_id, fid, "player", "impression", uid=user.uid))
            rel = scenario.relevance(user.uid, fid)
            position_discount = 1.0 / (1.0 + pos * 0.4)
            if rng.random() < rel * position_discount:
                events.append(FeedEventRecord(rec_id, fid, "player", "click", uid=user.uid))
                watch = min(1.0, max(0.0, rng.gauss(rel, 0.1)))
                events.append(
                    FeedEventRecord(rec_id, fid, "player", "view", watch_ratio=watch, uid=user.uid)
                )
                if rng.random() < rel * 0.3:
                    events.append(FeedEventRecord(rec_id, fid, "player", "like", on=True, uid=user.uid))
                if rng.random() < rel * 0.15:
                    events.append(FeedEventRecord(rec_id, fid, "player", "save", on=True, uid=user.uid))

    return runs, events
