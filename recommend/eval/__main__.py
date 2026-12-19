"""CLI: measure recommendation quality metrics.

Examples:
    uv run python -m recommend.eval                 # v2 baseline (simulated scenario)
    uv run python -m recommend.eval --algo both     # v2 vs v3 comparison (needs stage 2+)
    uv run python -m recommend.eval --json          # machine-readable output

Source is the offline simulation by default (no infra). A real-log source (Postgres) is
implemented in datasets.load_from_postgres but requires a live DB (실인프라 연결 필요).
"""

from __future__ import annotations

import argparse
import json
import sys

from recommend.eval.metrics import evaluate, format_table
from recommend.eval.rankers import make_v2_ranker, make_v3_ranker
from recommend.eval.simulation import build_scenario, simulate_eval

V2 = "tag-affinity-v2"
V3 = "reco-ml-v3"

# Success criteria (the user's thresholds).
CRITERIA = {
    "ctr": ("CTR", "rel", 0.10),  # +10% relative
    "completion_rate": ("completionRate", "abs", 0.05),  # +5 percentage points
    "coverage": ("coverage", "guard", 0.0),  # must not drop
    "p95_latency_ms": ("p95_latency_ms", "guard_high", 0.0),  # must not worsen
}


def _check_criteria(v2, v3) -> list[str]:
    lines = []
    for attr, (label, mode, thresh) in CRITERIA.items():
        a, b = getattr(v2, attr), getattr(v3, attr)
        if mode == "rel":
            ok = a > 0 and (b - a) / a >= thresh
            delta = f"{((b - a) / a * 100):+.1f}%" if a else "n/a"
            lines.append(f"  {label}: {a:.3f} -> {b:.3f} ({delta})  target +{thresh*100:.0f}%  [{'OK' if ok else '미달'}]")
        elif mode == "abs":
            ok = (b - a) >= thresh
            lines.append(f"  {label}: {a:.3f} -> {b:.3f} ({b-a:+.3f})  target +{thresh:.2f}  [{'OK' if ok else '미달'}]")
        elif mode == "guard":
            ok = b >= a - 1e-9
            lines.append(f"  {label}: {a:.3f} -> {b:.3f} (하락 금지)  [{'OK' if ok else '미달'}]")
        elif mode == "guard_high":
            ok = b <= a + 1e-9
            lines.append(f"  {label}: {a:.1f} -> {b:.1f} ms (악화 금지)  [{'OK' if ok else '미달'}]")
    return lines


def _average(per_seed: list[dict]) -> dict:
    """Average a list of {algo: Metrics} dicts field-by-field (for stable reporting)."""
    from dataclasses import fields

    from recommend.eval.metrics import Metrics

    algos = per_seed[0].keys()
    out = {}
    numeric = [f.name for f in fields(Metrics) if f.name != "algorithm_version"]
    for algo in algos:
        acc = {name: sum(d[algo].to_dict()[name] for d in per_seed) / len(per_seed) for name in numeric}
        out[algo] = Metrics(algorithm_version=algo, **acc)
    return out


def _eval_one_seed(seed: int, algo: str, k: int) -> tuple[dict, list[str]]:
    scenario = build_scenario(seed=seed)
    runs, events, missing = [], [], []
    if algo in ("v2", "both"):
        r, e = simulate_eval(make_v2_ranker(scenario, k), V2, scenario, k=k)
        runs += r
        events += e
    if algo in ("v3", "both"):
        v3 = make_v3_ranker(scenario, k)
        if v3 is None:
            missing.append(V3)
        else:
            r, e = simulate_eval(v3, V3, scenario, k=k)
            runs += r
            events += e
    return evaluate(runs, events, catalog_size=len(scenario.catalog)), missing


def _run_pg(args) -> int:
    """Evaluate real logs from PostgreSQL. Data never leaves the host — only metrics print.

    Run this INSIDE the private network:
        DATABASE_URL=postgresql+psycopg://... uv run python -m recommend.eval --source pg --algo both
    """
    import os

    from recommend.eval.datasets import load_from_postgres

    dsn = args.database_url or os.environ.get("DATABASE_URL")
    if not dsn:
        print("ERROR: set --database-url or $DATABASE_URL", file=sys.stderr)
        return 2
    runs, events = load_from_postgres(dsn)
    if not runs:
        print("[주의] feed_recommendation 로그가 0건입니다 (아직 데이터가 안 쌓였을 수 있음).", file=sys.stderr)
    metrics = evaluate(runs, events)  # coverage needs catalog size; omitted for real logs
    if args.json:
        print(json.dumps({k: m.to_dict() for k, m in metrics.items()}, ensure_ascii=False, indent=2))
    else:
        print(f"source: PostgreSQL (real logs) · runs={len(runs)} events={len(events)}")
        print(format_table(metrics) if metrics else "(no runs)")
        v2k, v3k = "tag-affinity-v2", "reco-ml-v3"
        if v2k in metrics and v3k in metrics:
            print("\n성공 기준 판정:")
            print("\n".join(_check_criteria(metrics[v2k], metrics[v3k])))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recommend.eval")
    parser.add_argument("--algo", choices=["v2", "v3", "both"], default="v2")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seeds", type=str, default=None, help="comma list, e.g. 7,11,23 (averaged)")
    parser.add_argument("--source", choices=["sim", "pg"], default="sim",
                        help="sim = offline simulation; pg = real logs from PostgreSQL")
    parser.add_argument("--database-url", default=None, help="DSN for --source pg (else $DATABASE_URL)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.source == "pg":
        return _run_pg(args)

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    per_seed = []
    missing: list[str] = []
    for seed in seeds:
        m, miss = _eval_one_seed(seed, args.algo, args.k)
        per_seed.append(m)
        missing = miss
    metrics = _average(per_seed) if len(per_seed) > 1 else per_seed[0]

    if args.json:
        print(json.dumps({k: m.to_dict() for k, m in metrics.items()}, ensure_ascii=False, indent=2))
    else:
        print("source: OFFLINE SIMULATION (synthetic scenario; 실로그 연결 시 datasets.load_from_postgres)")
        print(format_table(metrics))
        if args.algo == "both" and V2 in metrics and V3 in metrics:
            print("\n성공 기준 판정:")
            print("\n".join(_check_criteria(metrics[V2], metrics[V3])))
    if missing:
        print(f"\n[실인프라/미구현] 다음 알고리즘을 건너뜀: {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
