"""reco-ml-v3 pipeline: CF embeddings -> kNN candidates (+ cold-start candidates) -> LTR.

V3Ranker is trained from recommendation logs (the exact records lattae already collects) plus
the catalog. It is used both by the offline simulation and (stage 4) by the API.

Honesty note: trained/evaluated here on the OFFLINE SIMULATION. On real traffic, feed the same
V3Ranker real logs + the real catalog; the ES kNN candidate source replaces InMemoryKnn.
"""

from __future__ import annotations

import math

from recommend.candidates.knn import InMemoryKnn
from recommend.eval.records import FeedEventRecord, RecommendationRunRecord
from recommend.explain.reasons import Explainer, ExplainSignals, TemplatedExplainer
from recommend.feed.ranking import _theme_of
from recommend.feed.types import FeedPreferences, FeedVideo, Reaction
from recommend.ranker.cf import train_cf
from recommend.ranker.features import extract, freshness, tag_affinity
from recommend.ranker.model import train_ltr
from recommend.realtime.features import RealtimeFeatureStore
from recommend.training.labels import build_labels, to_implicit_feedback

ALGORITHM_VERSION = "reco-ml-v3"
_KNN_CANDIDATES = 40
_CONTENT_CANDIDATES = 40
_FRESH_CANDIDATES = 30
_REALTIME_WEIGHT = 0.05  # additive session-recency boost (off unless a store is injected)


class V3Ranker:
    def __init__(
        self,
        catalog: list[FeedVideo],
        stocks,
        training_runs: list[RecommendationRunRecord],
        training_events: list[FeedEventRecord],
        now: float,
        dim: int = 16,
        seed: int = 0,
        cf_iters: int = 80,
        realtime: RealtimeFeatureStore | None = None,
        explainer: Explainer | None = None,
    ):
        self._cf_iters = cf_iters
        self.catalog = {v.id: v for v in catalog}
        self.now = now
        self.realtime = realtime
        self.explainer = explainer or TemplatedExplainer()
        all_items = list(self.catalog)
        runs_by_id = {r.event_id: r for r in training_runs}
        examples = build_labels(training_runs, training_events)

        # Serving CF: trained on ALL interactions for the best embeddings.
        self.cf = train_cf(to_implicit_feedback(examples), dim=dim, iters=cf_iters, all_items=all_items, seed=seed)
        self.knn = InMemoryKnn(self.cf.item_vectors)

        # Cross-fitting to train the LTR WITHOUT leakage: the cf_score feature for each LTR
        # example comes from a CF model trained on the *other* fold, so it reflects
        # generalizable latent affinity rather than memorized training positives. (Without
        # this the LTR over-weights cf_score and v3 generalizes worse than v2.)
        fold_a = [ex for i, ex in enumerate(examples) if i % 2 == 0]
        fold_b = [ex for i, ex in enumerate(examples) if i % 2 == 1]
        cf_a = train_cf(to_implicit_feedback(fold_a), dim=dim, iters=cf_iters, all_items=all_items, seed=seed)
        cf_b = train_cf(to_implicit_feedback(fold_b), dim=dim, iters=cf_iters, all_items=all_items, seed=seed)

        ltr_data: list[tuple[list[float], int]] = []
        for scoring_cf, fold in ((cf_a, fold_b), (cf_b, fold_a)):
            for ex in fold:
                run = runs_by_id.get(ex.recommendation_id)
                video = self.catalog.get(ex.feed_id)
                if run is None or video is None:
                    continue
                prefs = run.preferences if isinstance(run.preferences, FeedPreferences) else FeedPreferences()
                cf_score = scoring_cf.score(ex.uid, ex.feed_id)
                ltr_data.append((extract(cf_score, prefs, video, now, ex.position), 1 if ex.clicked else 0))
        # cf_score is feature index 0; constrain its weight >= 0 (collaborative affinity must
        # not reduce predicted relevance) so noisy CF can only help or be ignored.
        self.ltr = train_ltr(ltr_data, seed=seed, non_negative_features=frozenset({0}))

    def _content_candidates(self, prefs: FeedPreferences, exclude: set[str]) -> list[str]:
        scored = [
            (tag_affinity(prefs, v), fid)
            for fid, v in self.catalog.items()
            if fid not in exclude and tag_affinity(prefs, v) > 0
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [fid for _, fid in scored[:_CONTENT_CANDIDATES]]

    def _fresh_candidates(self, exclude: set[str]) -> list[str]:
        scored = [
            (freshness(v, self.now), fid)
            for fid, v in self.catalog.items()
            if fid not in exclude
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [fid for _, fid in scored[:_FRESH_CANDIDATES]]

    def candidates(self, uid: str, prefs: FeedPreferences, exclude: set[str]) -> set[str]:
        cand: set[str] = set()
        user_vec = self.cf.user_vector(uid)
        if any(abs(x) > 1e-9 for x in user_vec):  # warm user -> latent kNN
            cand |= set(self.knn.query(user_vec, _KNN_CANDIDATES, exclude))
        cand |= set(self._content_candidates(prefs, exclude))  # cold-safe
        cand |= set(self._fresh_candidates(exclude))  # cold-safe / exploration
        return cand - exclude

    def rank(
        self, preferences: FeedPreferences, history: dict[str, Reaction], uid: str, k: int
    ) -> list[str]:
        exclude = set(history.keys())
        cand = self.candidates(uid, preferences, exclude)
        rt = self.realtime.user_features(uid) if self.realtime else None
        scored = []
        for fid in cand:
            video = self.catalog.get(fid)
            if video is None:
                continue
            cf_score = self.cf.score(uid, fid)
            # position=0 at serving: strips position bias learned at training time.
            prob = self.ltr.prob(extract(cf_score, preferences, video, self.now, 0))
            if rt is not None:  # optional session-recency boost
                prob += _REALTIME_WEIGHT * rt.affinity(video)
            scored.append((prob, fid))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [fid for _, fid in scored[:k]]

    def _tag_match_label(self, preferences: FeedPreferences, video: FeedVideo) -> str | None:
        selected = {_theme_of(k) for k in preferences.keywords}
        for tag in video.news_tags:
            if _theme_of(tag.label) in selected:
                return tag.label
        return None

    def explain(self, uid: str, preferences: FeedPreferences, feed_id: str) -> list[str]:
        """Human-readable reasons for recommending ``feed_id`` to this user."""
        video = self.catalog.get(feed_id)
        if video is None:
            return ["새로운 뉴스"]
        rt = self.realtime.user_features(uid) if self.realtime else None
        signals = ExplainSignals(
            tag_match=self._tag_match_label(preferences, video),
            cf_affinity=self.cf.score(uid, feed_id),
            freshness=freshness(video, self.now),
            realtime_affinity=rt.affinity(video) if rt is not None else 0.0,
        )
        return self.explainer.explain(signals)

    def rank_with_reasons(
        self, preferences: FeedPreferences, history: dict[str, Reaction], uid: str, k: int
    ) -> list[tuple[str, list[str]]]:
        return [
            (fid, self.explain(uid, preferences, fid))
            for fid in self.rank(preferences, history, uid, k)
        ]


def build_v3_ranker(scenario, k: int):
    """Adapter for the simulation: returns rank_fn(user) -> [feed_id]."""
    ranker = V3Ranker(
        catalog=scenario.catalog,
        stocks=scenario.stocks,
        training_runs=scenario.history_runs,
        training_events=scenario.history_events,
        now=scenario.now,
    )

    def rank(user):
        return ranker.rank(user.preferences, user.history, user.uid, k)

    return rank
