"""Recommendation reasons / explanations.

ExplainSignals carries the per-item signals the ranker already computed; explainers turn them
into user-facing text. Kept separate from ranking so the LLM path can be swapped in without
touching the ranker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# Thresholds above which a signal is worth mentioning.
_CF_MIN = 0.3
_FRESH_MIN = 0.6
_RT_MIN = 0.5


@dataclass(frozen=True)
class ExplainSignals:
    tag_match: str | None = None  # matched interest label, if any
    cf_affinity: float = 0.0
    freshness: float = 0.0
    realtime_affinity: float = 0.0
    exploration: bool = False


class Explainer(Protocol):
    def explain(self, signals: ExplainSignals) -> list[str]: ...


class TemplatedExplainer:
    """Deterministic, rule-based reasons. No infra."""

    def explain(self, signals: ExplainSignals) -> list[str]:
        if signals.exploration:
            return ["새로운 주제 둘러보기"]
        reasons: list[str] = []
        if signals.tag_match:
            reasons.append(f"관심 주제 '{signals.tag_match}' 관련 뉴스")
        if signals.cf_affinity >= _CF_MIN:
            reasons.append("비슷한 취향의 사용자들이 많이 본 콘텐츠")
        if signals.realtime_affinity >= _RT_MIN:
            reasons.append("방금 본 주제와 이어지는 콘텐츠")
        if signals.freshness >= _FRESH_MIN:
            reasons.append("방금 올라온 최신 뉴스")
        return reasons or ["새로운 뉴스"]


class OllamaExplainer:
    """LLM-written explanations via Ollama, with a templated fallback.

    실인프라 연결 필요 for the LLM path (needs a running Ollama). With no client it degrades
    gracefully to TemplatedExplainer, so the service always returns a reason.
    """

    def __init__(self, client=None, model: str = "llama3", fallback: Explainer | None = None):
        self._client = client
        self._model = model
        self._fallback = fallback or TemplatedExplainer()

    def explain(self, signals: ExplainSignals) -> list[str]:
        if self._client is None:
            return self._fallback.explain(signals)
        return self._generate(signals)  # pragma: no cover - needs Ollama

    def _generate(self, signals: ExplainSignals) -> list[str]:  # pragma: no cover
        prompt = (
            "다음 신호를 바탕으로 이 뉴스를 추천하는 이유를 한 문장으로, 정보 제공 톤으로 써줘. "
            f"관심태그={signals.tag_match}, 협업친화도={signals.cf_affinity:.2f}, "
            f"신선도={signals.freshness:.2f}, 실시간관심={signals.realtime_affinity:.2f}"
        )
        resp = self._client.generate(model=self._model, prompt=prompt)
        text = (resp or {}).get("response", "").strip()
        return [text] if text else self._fallback.explain(signals)
