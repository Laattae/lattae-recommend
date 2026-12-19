from fastapi import APIRouter, Request

from recommend.experiment import V2, V3, assign_variant
from recommend.feed.ranking import recommend
from recommend.feed.types import (
    history_from_dict,
    preferences_from_dict,
    stock_from_dict,
    video_from_dict,
)
from recommend.schemas import RankedItem, RecommendRequest, RecommendResponse

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/feed/recommendations", response_model=RecommendResponse)
def feed_recommendations(request: RecommendRequest, http: Request) -> RecommendResponse:
    """Server-side feed ranking with A/B branching.

    - v2 (tag-affinity-v2): the ported heuristic, computed from the request payload.
    - v3 (reco-ml-v3): served only if a trained ranker is registered at app.state.v3_ranker;
      otherwise we gracefully fall back to v2 (and say so via assignedVariant != algorithmVersion).
    """
    payload = request.model_dump()
    opts = payload["options"]

    assigned = (
        assign_variant(opts["uid"], opts["v3Share"])
        if (opts["abTest"] and opts.get("uid"))
        else V2
    )
    v3_ranker = getattr(http.app.state, "v3_ranker", None)

    if assigned == V3 and v3_ranker is not None:
        served, items = _serve_v3(v3_ranker, payload, opts)
    else:
        served, items = _serve_v2(payload, opts)

    return RecommendResponse(algorithmVersion=served, assignedVariant=assigned, items=items)


def _serve_v2(payload: dict, opts: dict) -> tuple[str, list[RankedItem]]:
    items = [video_from_dict(v) for v in payload["items"]]
    by_id = {v.id: v for v in items}
    recent = [by_id[i] for i in opts.get("recent", []) if i in by_id]
    ranked = recommend(
        items,
        [stock_from_dict(s) for s in payload["stocks"]],
        preferences_from_dict(payload["preferences"]),
        history_from_dict(payload["history"]),
        now=opts.get("now"),
        exclude=set(opts.get("exclude", [])),
        limit=opts.get("limit"),
        offset=opts.get("offset", 0),
        recent=recent,
    )
    return V2, [
        RankedItem(
            feedId=row.video.id,
            articleId=row.video.article_id,
            position=position,
            score=row.score,
            reasons=row.reasons,
            exploration=row.exploration,
        )
        for position, row in enumerate(ranked)
    ]


def _serve_v3(ranker, payload: dict, opts: dict) -> tuple[str, list[RankedItem]]:
    prefs = preferences_from_dict(payload["preferences"])
    history = history_from_dict(payload["history"])
    k = opts.get("limit") or 10
    pairs = ranker.rank_with_reasons(prefs, history, opts["uid"], k)
    items = []
    for position, (feed_id, reasons) in enumerate(pairs):
        video = ranker.catalog.get(feed_id)
        items.append(
            RankedItem(
                feedId=feed_id,
                articleId=video.article_id if video else feed_id,
                position=position,
                score=float(k - position),
                reasons=reasons,
                exploration=False,
            )
        )
    return V3, items
