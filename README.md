# lattae-recommend

Recommendation service for lattae. FastAPI HTTP service that serves the feed ranking
server-side. It currently runs `tag-affinity-v2` — a faithful port of the client ranker
in lattae-app — as the baseline, to be evolved into a server-side ML ranker without
changing the API contract.

## 아키텍처 & 데이터 플로우 (Architecture & Data Flow)

> 범례 — **실선/박스**: 로컬에서 실제 구현·실행·테스트됨. **점선(주황)**: 어댑터/인터페이스만
> 있고 실인프라 연결 필요(ES·Flink/Redis·Ollama). 모든 다이어그램은 GitHub에서 자동 렌더링됩니다.

### 1) 전체 구조 — 무엇이 어디에 사는가

추천은 **온라인 서빙**, **오프라인 학습**, **평가** 세 경로로 나뉘고, 그 사이를 **로그(PostgreSQL)**
가 잇습니다. 사용자의 행동 로그가 곧 학습 데이터가 되는 **피드백 루프**가 핵심입니다.

```mermaid
flowchart TB
  subgraph CLIENT["lattae-app 클라이언트"]
    APP["Web / PWA 피드"]
  end
  subgraph CORE["core 노드 (온라인)"]
    API["Spring API"]
    REC["lattae-recommend (FastAPI)"]
    V2["tag-affinity-v2 (휴리스틱 포팅)"]
    V3["reco-ml-v3 (CF + LTR)"]
  end
  PG[("PostgreSQL<br/>feed_recommendation · feed_event")]
  subgraph OFFLINE["오프라인 학습/평가 (batch)"]
    TRN["training: 로그 → 라벨셋"]
    MODEL["CF(BPR) + LTR 랭커"]
    EVAL["eval: CTR·완료율·coverage·p95"]
  end
  subgraph INFRA["실인프라 (어댑터만 · 연결 필요)"]
    ES[("Elasticsearch kNN")]
    RT[("Flink / Redis 실시간 피처")]
    LLM["Ollama 설명 LLM"]
  end

  APP -->|"추천 요청"| API
  API --> REC
  REC --> V2
  REC -->|"A/B 배정"| V3
  APP -->|"노출·클릭·시청"| API
  API -->|"로그 적재"| PG
  PG -->|"학습 데이터"| TRN
  TRN --> MODEL
  MODEL -->|"모델 로드"| V3
  PG -->|"평가"| EVAL
  V3 -. 후보검색 .-> ES
  V3 -. 세션피처 .-> RT
  V3 -. 왜추천 .-> LLM

  classDef infra stroke-dasharray:5 5,stroke:#e67e22;
  class ES,RT,LLM infra;
```

### 2) 온라인 서빙 흐름 — 요청 한 번에 벌어지는 일

A/B 배정으로 v2(휴리스틱) 또는 v3(ML)를 고르고, v3 모델이 없으면 **v2로 우아하게 폴백**합니다.
응답 후 사용자의 반응이 다시 로그로 돌아가 다음 학습에 반영됩니다.

```mermaid
sequenceDiagram
  participant U as Web / PWA
  participant API as Spring API
  participant R as lattae-recommend
  participant V3 as V3Ranker
  U->>API: 추천 요청 (uid, 선호, 이력)
  API->>R: POST /feed/recommendations
  R->>R: A/B 배정 (assign_variant)
  alt v3 모델 로드됨 & v3 배정
    R->>V3: rank(선호, 이력, uid)
    V3->>V3: 후보 생성 → 피처 → LTR 점수 → 설명
    V3-->>R: Top-N + 추천 사유
  else v2 (기본 또는 폴백)
    R->>R: tag-affinity-v2 랭킹
  end
  R-->>API: {algorithmVersion, items[]}
  API-->>U: 개인화 피드
  U->>API: 노출 / 클릭 / 시청 이벤트
  API->>API: feed_event 기록 (피드백 루프)
```

### 3) reco-ml-v3 내부 — 후보생성 → 랭킹 → 설명

```mermaid
flowchart LR
  REQ["요청: uid · 선호 · 이력"] --> CAND
  subgraph CAND["① 후보 생성"]
    KNN["CF kNN (warm)"]
    CON["콘텐츠 태그 (cold)"]
    FRE["최신성 (cold)"]
  end
  CAND --> FEAT["② 피처: cf · tag · freshness · position"]
  FEAT --> SCORE["③ LTR 점수화 (serve position=0)"]
  SCORE --> TOPN["④ Top-N 선택"]
  TOPN --> EXP["⑤ 설명 생성 (사유)"]
  EXP --> OUT["추천 결과 + 왜 추천"]
```

### 4) 오프라인 학습 파이프라인 — 로그가 모델이 되기까지

로그는 **노출(impression) 슬롯 단위로 라벨링**되고 position을 함께 보존해 **편향 보정**에 씁니다.
CF는 BPR로 잠재 취향을 학습하고, LTR은 **교차적합(cross-fit)**으로 누수 없이 가중치를 학습합니다.

```mermaid
flowchart LR
  PG[("feed_recommendation<br/>+ feed_event")] -->|"build_labels"| L["라벨셋<br/>(노출 슬롯 · position)"]
  L -->|"to_implicit_feedback"| FB["positives (uid, item, 신뢰도)"]
  FB -->|"BPR"| CF["CF 임베딩"]
  L -->|"cross-fit"| LTR["LTR 로지스틱<br/>(cf · tag · fresh · pos)"]
  CF --> V3["V3Ranker"]
  LTR --> V3
```

> **데이터 출처 두 가지** — 실제 수치는 `datasets.load_from_postgres`(위 PG 경로, 실로그)에서,
> 인프라 없는 개발 환경에서는 `recommend/eval/simulation.py`의 **오프라인 시뮬레이션**(위치 편향
> 클릭 모델 + 잠재 CF 신호)에서 나옵니다. 지금까지 공개된 v2/v3 비교 수치는 모두 **시뮬레이션** 기준입니다.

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
  - **Server catalog**: omit `items` and the service ranks over `CATALOG_URL` (the same `catalog.json` the app and admin read), cached for `CATALOG_TTL_SECONDS` with ETag revalidation. A failed native refresh keeps the last good native catalog; if none was ever loaded the endpoint returns 503.
  - **YouTube candidates**: also set `YOUTUBE_CATALOG_URL` to `http://lattae-api:8080/api/feed/youtube` in the cluster. Public YouTube candidates are combined with the native catalog before v2 ranking, so reels do not silently lose external videos when using server recommendations. This endpoint already applies publication and playback policy; the recommender needs no YouTube API key. The memory-only external snapshot shares the catalog TTL (60 seconds by default). A successful empty response removes previously public videos, and a failed or malformed refresh drops external candidates while retaining native recommendations. `catalogVersion` identifies the combined snapshot. Hidden IDs are excluded from both sources before ranking.
  - `options.excludeFeedIds` removes feed ids (operator-hidden videos) before ranking.
  - In production lattae-api calls this from `POST /api/me/feed/ranking` with the user's uid from the Firebase token; the service has no ingress (Infra `deploy/k8s/lattae/templates/recommend.yaml`).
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
