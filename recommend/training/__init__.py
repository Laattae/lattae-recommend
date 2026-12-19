"""Training-data pipeline (P2-b): turn recommendation logs into a labeled dataset.

The logs lattae already collects (feed_recommendation runs + feed_event actions) become
per-slot labeled examples — the training input for the CF/ranker in stage 2. Position is
carried through so downstream training can correct for position bias.
"""
