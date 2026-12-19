"""A/B variant assignment.

Deterministic, sticky bucketing by uid (same user always lands in the same variant for a
given salt/share) — so the client logs each run under its assigned algorithmVersion and the
existing evaluation API can compare v2 vs v3 directly.
"""

from __future__ import annotations

import hashlib

V2 = "tag-affinity-v2"
V3 = "reco-ml-v3"


def _bucket(uid: str, salt: str) -> float:
    digest = hashlib.md5(f"{salt}:{uid}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def assign_variant(uid: str, v3_share: float = 0.5, salt: str = "feed-reco") -> str:
    """Return V3 for a ``v3_share`` fraction of users, else V2. Sticky per uid."""
    if not uid or v3_share <= 0.0:
        return V2
    if v3_share >= 1.0:
        return V3
    return V3 if _bucket(uid, salt) < v3_share else V2
