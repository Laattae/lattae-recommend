"""Implicit-feedback collaborative filtering via pure-Python SGD matrix factorization.

Input is (uid, feed_id, confidence) positives (from training.labels.to_implicit_feedback).
We factor the implicit preference matrix: observed positives have target 1 with their
confidence weight; sampled unobserved pairs have target 0 with weight 1. Output is user and
item latent vectors whose dot product estimates affinity — the signal the heuristic v2 ranker
cannot represent.

No numpy dependency on purpose (keeps the service dependency-light and fully reproducible).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class CfModel:
    user_vectors: dict[str, list[float]]
    item_vectors: dict[str, list[float]]
    dim: int

    def user_vector(self, uid: str) -> list[float]:
        return self.user_vectors.get(uid, [0.0] * self.dim)

    def item_vector(self, feed_id: str) -> list[float]:
        return self.item_vectors.get(feed_id, [0.0] * self.dim)

    def score(self, uid: str, feed_id: str) -> float:
        u = self.user_vectors.get(uid)
        v = self.item_vectors.get(feed_id)
        if u is None or v is None:
            return 0.0
        return sum(x * y for x, y in zip(u, v))


def train_cf(
    feedback: list[tuple[str, str, float]],
    dim: int = 16,
    iters: int = 80,
    lr: float = 0.05,
    reg: float = 0.01,
    negatives: int = 1,
    seed: int = 0,
    all_items: list[str] | None = None,
) -> CfModel:
    """BPR matrix factorization (Bayesian Personalized Ranking) for implicit feedback.

    For each (user, positive_item), sample a non-interacted negative and push the positive's
    score above the negative's: maximize sigmoid(score_pos - score_neg). This pairwise ranking
    objective recovers latent user*item structure far better than pointwise regression with
    random negatives, which is what we need for CF to actually add signal over content tags.
    """
    rng = random.Random(seed)
    users = sorted({u for u, _, _ in feedback})
    items = sorted(set(([f for _, f, _ in feedback]) + (all_items or [])))
    if not users or not items:
        return CfModel({}, {}, dim)

    def init_vec() -> list[float]:
        return [rng.gauss(0, 0.1) for _ in range(dim)]

    user_vectors = {u: init_vec() for u in users}
    item_vectors = {i: init_vec() for i in items}
    item_list = items
    positives_by_user: dict[str, set[str]] = {}
    for uid, feed_id, _ in feedback:
        positives_by_user.setdefault(uid, set()).add(feed_id)

    def dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    for _ in range(iters):
        rng.shuffle(feedback)
        for uid, pos_id, _ in feedback:
            u = user_vectors[uid]
            pos = item_vectors.get(pos_id)
            if pos is None:
                continue
            user_pos = positives_by_user[uid]
            for _ in range(negatives):
                neg_id = item_list[rng.randrange(len(item_list))]
                if neg_id in user_pos:
                    continue
                neg = item_vectors[neg_id]
                diff = dot(u, pos) - dot(u, neg)
                g = _sigmoid(-diff)  # d/dx log sigmoid(x) = sigmoid(-x)
                u_old = u[:]
                for d in range(dim):
                    u[d] += lr * (g * (pos[d] - neg[d]) - reg * u[d])
                    pos[d] += lr * (g * u_old[d] - reg * pos[d])
                    neg[d] += lr * (-g * u_old[d] - reg * neg[d])

    return CfModel(user_vectors=user_vectors, item_vectors=item_vectors, dim=dim)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))
