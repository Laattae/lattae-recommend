# lattae-recommend

Recommendation service for lattae. FastAPI HTTP service that serves the feed ranking
server-side. It currently runs `tag-affinity-v2` — a faithful port of the client ranker
in lattae-app — as the baseline, to be evolved into a server-side ML ranker without
changing the API contract.

## Stack

- Python 3.13, managed with [uv](https://docs.astral.sh/uv/)
- FastAPI + Uvicorn
- SQLAlchemy 2 + psycopg 3 (shares the lattae PostgreSQL)
- pydantic-settings for configuration

## Layout

```
recommend/
  main.py             FastAPI app + `lattae-recommend` entry point
  settings.py         env-backed configuration
  db.py               SQLAlchemy engine / session helpers (for upcoming ES/PG wiring)
  schemas.py          API request/response models
  api/routes.py       HTTP routes
  feed/
    types.py          domain types (mirror lattae-app src/feed/types.ts)
    ranking.py        tag-affinity-v2 ranker (port of ranking.ts)
tests/
  test_ranking_golden.py   TS↔Python parity tests
  test_api.py              endpoint tests
  golden/                  shared fixtures + generator + golden outputs
```

## Setup

```bash
cp .env.example .env        # adjust DATABASE_URL etc.
uv sync --extra dev
```

## Run

```bash
uv run lattae-recommend
# or: uv run uvicorn recommend.main:app --reload
```

## Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /feed/recommendations` → server-side feed ranking. Body: `{items, stocks, preferences, history, options}` (see `recommend/schemas.py`). Returns the ranked slate with `algorithmVersion`.
- `GET /docs` → interactive OpenAPI docs

## Feed ranking (`tag-affinity-v2`)

`recommend/feed/ranking.py` is a **line-for-line port** of lattae-app's
`src/feed/ranking.ts`, so the server reproduces the exact ordering the client produced
at decision time. It is the groundwork for evolving the heuristic ranker into a
server-side ML ranker (candidate retrieval via ES kNN, CF embeddings) without changing
the API contract.

### Golden parity tests

`tests/golden/gen_golden.mjs` runs the **real TypeScript** `recommend()`/`updateReaction()`
over shared fixtures and writes `golden*.json`. The Python tests assert byte-for-byte
parity against those outputs (scores match to 1e-9).

```bash
# Regenerate golden after changing ranking.ts (Node >= 22, no build step):
node --experimental-strip-types tests/golden/gen_golden.mjs
```

## reco-ml-v3 pipeline (roadmap P2-b → P3-c)

Server-side ML ranker that evolves the heuristic without changing the API contract:

- `recommend/training/` (P2-b) — logs → labeled dataset (`build_labels`, carries position
  for bias correction) → implicit-feedback positives for CF.
- `recommend/ranker/` (P3-a) — BPR collaborative filtering (`cf.py`) + logistic learning-to-rank
  (`model.py`) over `[cf, tag, freshness, position]`; cross-fit to avoid CF leakage, with a
  non-negative CF-weight constraint and position-bias correction (serve with position=0).
- `recommend/candidates/` (P3-a) — `InMemoryKnn` (used) + `ElasticsearchKnn` adapter (needs ES).
- `recommend/realtime/` (P3-b) — session-recency feature store (`InMemoryFeatureStore`;
  `RedisFeatureStore` needs Flink/Redis).
- `recommend/explain/` (P3-b) — `TemplatedExplainer` + `OllamaExplainer` (LLM, needs Ollama).
- `recommend/pipeline/v3.py` — `V3Ranker` ties it together.
- `recommend/experiment.py` + API (P3-c) — sticky A/B assignment; `/feed/recommendations`
  serves v3 when a model is registered at `app.state.v3_ranker`, else falls back to v2.

### Evaluation harness

`recommend/eval/` computes CTR, completionRate, likeRate, saveRate, avgWatchRatio, coverage,
p95 latency with lattae-api's impression-based denominator. Source is an **offline simulation**
(position-biased click model + a latent CF factor); real-log numbers come from
`datasets.load_from_postgres` (needs the lattae DB).

```bash
uv run python -m recommend.eval                       # v2 baseline
uv run python -m recommend.eval --algo both --seeds 7,11,23   # v2 vs v3, averaged
```

Honest result on the simulation (averaged over seeds): v3 modestly beats v2 (CTR +2%,
completionRate +0.7pt, coverage +5pt) and consistently improves avg-relevance@10 every seed,
but does NOT hit the aggressive business targets (+10% CTR / +5pt completion); p95 latency
rises (15→35ms base; server ML vs client heuristic) yet stays well under 100ms. CF's direct
ranking lift is small because the latent factor is only weakly recoverable from the limited
simulated logs — the gain should grow with real interaction volume.

## Test

```bash
uv run pytest        # golden parity + ML pipeline + API tests (no Node needed)
```
