"""Candidate generation: narrow the catalog to a few hundred candidates before ranking.

Warm path uses vector kNN over learned CF item embeddings; cold path (new users/items) is
handled by the v3 pipeline mixing in content- and freshness-based candidates.
"""
