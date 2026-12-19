"""Learning-to-rank model: logistic regression over the feature vector (pure-Python SGD).

Trained to predict click from [cf_score, tag_affinity, freshness, position]. Position is a
real feature at training time so the model attributes some clicks to position rather than
relevance; at serving time we score with position=0, which removes position bias from the
ranking (a standard, cheap debiasing trick).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


@dataclass
class Ltr:
    weights: list[float]  # weights[0] is bias; weights[1:] align to the feature vector

    def prob(self, features: list[float]) -> float:
        z = self.weights[0] + sum(w * f for w, f in zip(self.weights[1:], features))
        return _sigmoid(z)


def train_ltr(
    examples: list[tuple[list[float], int]],
    iters: int = 200,
    lr: float = 0.1,
    reg: float = 0.001,
    seed: int = 0,
    non_negative_features: frozenset[int] = frozenset(),
) -> Ltr:
    """Logistic-regression LTR via SGD.

    ``non_negative_features`` lists feature indices whose weight is constrained to be >= 0
    (projected gradient). Use it for features with a known sign — e.g. the CF affinity score:
    collaborative affinity should never *reduce* predicted relevance, so on noisy data we clamp
    its weight to 0 rather than let it pick up a spurious negative. This makes v3 robust: CF can
    only help or be ignored, never actively hurt.
    """
    if not examples:
        return Ltr(weights=[0.0])
    n_features = len(examples[0][0])
    weights = [0.0] * (n_features + 1)
    rng = random.Random(seed)
    data = list(examples)
    for _ in range(iters):
        rng.shuffle(data)
        for features, label in data:
            pred = _sigmoid(weights[0] + sum(w * f for w, f in zip(weights[1:], features)))
            error = label - pred
            weights[0] += lr * error
            for i, f in enumerate(features):
                weights[i + 1] += lr * (error * f - reg * weights[i + 1])
                if i in non_negative_features and weights[i + 1] < 0.0:
                    weights[i + 1] = 0.0
    return Ltr(weights=weights)
