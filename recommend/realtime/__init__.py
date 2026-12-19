"""Realtime features (P3-b): session-level signals updated from the event stream.

In production this is a Flink job writing a feature store (Redis). Here InMemoryFeatureStore
does the same math in-process so it is testable without infra. The v3 ranker consumes it as an
optional additive boost (recent-interest recency), kept off in the offline A/B to isolate CF.
"""
