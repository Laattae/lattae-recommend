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

## Test

```bash
uv run pytest        # golden parity + API tests (no Node needed)
```
