# 아키텍처와 데이터 흐름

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
