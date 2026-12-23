# lattae-recommend

**라때의 피드 추천 서비스(FastAPI).** 보유 종목과 시청 이력으로 뉴스 영상의 순서를 정한다.

라때는 보유 종목이 급하게 움직이면 바로 알리고, 그 이유를 근거와 함께 설명하는 서비스다. 전체 구조는 [조직 소개](https://github.com/Laattae)에 있다.

## 지금 상태

| 버전 | 방식 | 상태 |
| --- | --- | --- |
| `tag-affinity-v2` | 보유 종목, 태그, 반응, 최신성을 더한 규칙 점수 | **사용자에게 적용** |
| `reco-ml-v3` | 협업 필터링(BPR) + 순위 학습(LTR) | 운영에서 시작할 때 학습해 등록만 한다. **사용자에게는 내보내지 않는다** |

v3를 아직 쓰지 않는 까닭은 실제 사용 기록이 적기 때문이다. 시뮬레이션에서 v3의 클릭률은 v2보다 약 2% 높았지만 목표(+10%)에는 못 미쳤다. [순위 계산과 평가](docs/ranking.md) · [ADR 0037](https://github.com/Laattae/.github/blob/main/adr/0037-server-side-recommendation.md)

## 어떻게 도나

```mermaid
flowchart LR
    app[lattae-app] --> api[lattae-api] -->|사용자 · 보유 종목 · 이력| rec[lattae-recommend]
    cat[영상 목록 · YouTube 목록] --> rec
    rec -->|순위와 추천 사유| api --> app
    app -->|노출 · 시청 · 좋아요| api --> pg[(PostgreSQL)]
    pg -.학습 · 평가.-> rec
```

인터넷에 열지 않고 lattae-api만 부른다. 이 서비스가 멈추면 앱이 같은 규칙(v2)으로 순서를 정한다.

## 신경 쓴 점

- **앱과 서버의 순위가 같다.** v2는 앱의 TypeScript 코드를 옮긴 것이다. 실제 TypeScript를 돌린 결과와 점수를 1e-9까지 맞춰 보는 테스트가 있다.
- **노출된 것만 분모로 센다.** 추천했지만 화면에 나오지 않은 영상은 클릭률 계산에서 뺀다.
- **위치 편향을 보정한다.** 위에 있어서 눌린 것과 좋아서 눌린 것을 나눠 학습한다.

## 구조

```
recommend/
  main.py          FastAPI 앱
  api/             HTTP 경로
  feed/            v2 순위(ranking.py)
  training/        사용 기록 → 학습 데이터
  ranker/          협업 필터링(cf.py), 순위 학습(model.py)
  candidates/      후보 찾기
  pipeline/v3.py   v3 전체 흐름
  eval/            클릭률 · 완료율 · 다양성 · 지연 평가
tests/golden/      앱(TypeScript)과 결과를 맞춰 보는 기준
```

Elasticsearch, Redis, Ollama를 쓰는 부분은 연결 코드만 있고 운영에는 붙이지 않았다.

## 실행

Python 3.13과 [uv](https://docs.astral.sh/uv/)가 필요하다.

```sh
cp .env.example .env
uv sync --extra dev
uv run lattae-recommend       # 문서: /docs
```

## 테스트와 평가

```sh
uv run pytest                                                 # Node 없이 돈다
uv run python -m recommend.eval --algo both --seeds 7,11,23   # v2와 v3 비교(시뮬레이션)
node --experimental-strip-types tests/golden/gen_golden.mjs   # 앱의 순위 코드를 바꿨을 때 기준 다시 만들기
```

## 더 보기

- [아키텍처와 데이터 흐름](docs/architecture.md)
- [순위 계산: v2와 v3](docs/ranking.md)
- [API](docs/api.md)
