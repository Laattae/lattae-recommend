"""Pure metric computation over recommendation runs + feed events.

Semantics match lattae-api README §evaluation:
- The denominator is the number of *exposed slots* (slots with an impression), NOT the
  recommendation list length. Actions arriving without an impression are kept as rows but
  never inflate a rate.
- A slot is identified by (recommendation_id, feed_id, source); repeated views/impressions
  of the same slot are not double counted.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

from recommend.eval.records import (
    COMPLETION_THRESHOLD,
    FeedEventRecord,
    RecommendationRunRecord,
)


@dataclass(frozen=True)
class Metrics:
    algorithm_version: str
    runs: int
    recommended_items: int
    exposed_items: int
    clicked_items: int
    completed_items: int
    liked_items: int
    saved_items: int
    avg_watch_ratio: float
    ctr: float
    completion_rate: float
    like_rate: float
    save_rate: float
    coverage: float
    p95_latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    # Nearest-rank method.
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(
    runs: list[RecommendationRunRecord],
    events: list[FeedEventRecord],
    catalog_size: int | None = None,
) -> dict[str, Metrics]:
    """Return metrics keyed by algorithm_version."""
    run_by_id = {r.event_id: r for r in runs}
    algos = sorted({r.algorithm_version for r in runs})

    rec_feed: dict[str, set[str]] = defaultdict(set)
    rec_runs: dict[str, int] = defaultdict(int)
    latencies: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        rec_runs[r.algorithm_version] += 1
        if r.latency_ms is not None:
            latencies[r.algorithm_version].append(r.latency_ms)
        for item in r.items:
            rec_feed[r.algorithm_version].add(item.feed_id)

    exposed: dict[str, set[tuple]] = defaultdict(set)
    for e in events:
        run = run_by_id.get(e.recommendation_id)
        if run is None or e.type != "impression":
            continue
        exposed[run.algorithm_version].add((e.recommendation_id, e.feed_id, e.source))

    clicked: dict[str, set[tuple]] = defaultdict(set)
    completed: dict[str, set[tuple]] = defaultdict(set)
    liked: dict[str, set[tuple]] = defaultdict(set)
    saved: dict[str, set[tuple]] = defaultdict(set)
    watch: dict[str, list[float]] = defaultdict(list)
    for e in events:
        run = run_by_id.get(e.recommendation_id)
        if run is None:
            continue
        algo = run.algorithm_version
        slot = (e.recommendation_id, e.feed_id, e.source)
        if slot not in exposed[algo]:
            continue  # action without a recorded impression does not count
        if e.type == "click":
            clicked[algo].add(slot)
        elif e.type == "view":
            ratio = e.watch_ratio or 0.0
            watch[algo].append(ratio)
            if ratio >= COMPLETION_THRESHOLD:
                completed[algo].add(slot)
        elif e.type == "like" and e.on:
            liked[algo].add(slot)
        elif e.type == "save" and e.on:
            saved[algo].add(slot)

    results: dict[str, Metrics] = {}
    for algo in algos:
        exposed_n = len(exposed[algo])
        rate = (lambda n: n / exposed_n if exposed_n else 0.0)
        recommended_n = len(rec_feed[algo])
        results[algo] = Metrics(
            algorithm_version=algo,
            runs=rec_runs[algo],
            recommended_items=recommended_n,
            exposed_items=exposed_n,
            clicked_items=len(clicked[algo]),
            completed_items=len(completed[algo]),
            liked_items=len(liked[algo]),
            saved_items=len(saved[algo]),
            avg_watch_ratio=_mean(watch[algo]),
            ctr=rate(len(clicked[algo])),
            completion_rate=rate(len(completed[algo])),
            like_rate=rate(len(liked[algo])),
            save_rate=rate(len(saved[algo])),
            coverage=(recommended_n / catalog_size) if catalog_size else 0.0,
            p95_latency_ms=_p95(latencies[algo]),
        )
    return results


_ROWS = [
    ("runs", "runs", "{:.0f}"),
    ("exposed_items", "exposed", "{:.0f}"),
    ("ctr", "CTR", "{:.3f}"),
    ("completion_rate", "completionRate", "{:.3f}"),
    ("avg_watch_ratio", "avgWatchRatio", "{:.3f}"),
    ("like_rate", "likeRate", "{:.3f}"),
    ("save_rate", "saveRate", "{:.3f}"),
    ("coverage", "coverage", "{:.3f}"),
    ("p95_latency_ms", "p95_latency_ms", "{:.1f}"),
]


def format_table(metrics: dict[str, Metrics]) -> str:
    """Render a metrics-by-algorithm comparison table."""
    algos = list(metrics.keys())
    header = ["metric", *algos]
    lines = [header]
    for attr, label, fmt in _ROWS:
        row = [label]
        for algo in algos:
            row.append(fmt.format(getattr(metrics[algo], attr)))
        lines.append(row)
    widths = [max(len(r[c]) for r in lines) for c in range(len(header))]
    out = []
    for i, row in enumerate(lines):
        out.append("  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)))
        if i == 0:
            out.append("  ".join("-" * widths[c] for c in range(len(header))))
    return "\n".join(out)
