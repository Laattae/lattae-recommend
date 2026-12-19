"""Vector kNN candidate sources.

InMemoryKnn is a real brute-force cosine implementation used in tests and the offline
simulation. ElasticsearchKnn is the production shape (dense_vector kNN) — implemented as a
thin adapter but NOT exercised here (실인프라 연결 필요: needs a running ES cluster).
"""

from __future__ import annotations

import math
from typing import Protocol


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class CandidateSource(Protocol):
    def query(self, vector: list[float], k: int, exclude: set[str] | None = None) -> list[str]:
        ...


class InMemoryKnn:
    """Brute-force cosine kNN over an in-memory {feed_id: vector} index."""

    def __init__(self, vectors: dict[str, list[float]]):
        self._vectors = vectors

    def query(self, vector: list[float], k: int, exclude: set[str] | None = None) -> list[str]:
        exclude = exclude or set()
        scored = [
            (cosine(vector, vec), fid)
            for fid, vec in self._vectors.items()
            if fid not in exclude
        ]
        # Highest similarity first; stable tie-break by feed_id.
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [fid for _, fid in scored[:k]]


class ElasticsearchKnn:  # pragma: no cover - needs a live ES cluster
    """Production candidate source backed by Elasticsearch dense_vector kNN.

    실인프라 연결 필요. The query shape below is what we'd issue; swap InMemoryKnn for this
    once an ES endpoint is configured. Kept import-light so it never breaks local runs."""

    def __init__(self, client, index: str, field: str = "embedding"):
        self._client = client
        self._index = index
        self._field = field

    def query(self, vector: list[float], k: int, exclude: set[str] | None = None) -> list[str]:
        body = {
            "knn": {"field": self._field, "query_vector": vector, "k": k, "num_candidates": max(k * 10, 100)},
            "_source": False,
        }
        if exclude:
            body["knn"]["filter"] = {"bool": {"must_not": [{"ids": {"values": list(exclude)}}]}}
        resp = self._client.search(index=self._index, body=body)
        return [hit["_id"] for hit in resp["hits"]["hits"]]
