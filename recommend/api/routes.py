from fastapi import APIRouter, HTTPException, Request

from recommend.catalog import CatalogUnavailable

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

    catalog_version = None
    if payload["items"]:
        items = [video_from_dict(v) for v in payload["items"]]
        stocks = [stock_from_dict(s) for s in payload["stocks"]]
    else:
        source = getattr(http.app.state, "catalog", None)
        if source is None:
            items, stocks = [], [stock_from_dict(s) for s in payload["stocks"]]
        else:
            try:
                catalog = source.get()
            except CatalogUnavailable as error:
                raise HTTPException(status_code=503, detail="feed catalog unavailable") from error
            items, stocks, catalog_version = catalog.items, catalog.stocks, catalog.version
    hidden = set(opts.get("excludeFeedIds", []))
    if hidden:
        items = [v for v in items if v.id not in hidden]

    assigned = (
        assign_variant(opts["uid"], opts["v3Share"])
        if (opts["abTest"] and opts.get("uid"))
        else V2
    )
    v3_ranker = getattr(http.app.state, "v3_ranker", None)

    if assigned == V3 and v3_ranker is not None:
        served, ranked = _serve_v3(v3_ranker, payload, opts, hidden)
    else:
        served, ranked = _serve_v2(items, stocks, payload, opts)

    return RecommendResponse(
        algorithmVersion=served, assignedVariant=assigned, items=ranked, catalogVersion=catalog_version
    )


def _serve_v2(items: list, stocks: list, payload: dict, opts: dict) -> tuple[str, list[RankedItem]]:
    by_id = {v.id: v for v in items}
    recent = [by_id[i] for i in opts.get("recent", []) if i in by_id]
    ranked = recommend(
        items,
        stocks,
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


def _serve_v3(ranker, payload: dict, opts: dict, hidden: set[str]) -> tuple[str, list[RankedItem]]:
    prefs = preferences_from_dict(payload["preferences"])
    history = history_from_dict(payload["history"])
    k = opts.get("limit") or 10
    pairs = [p for p in ranker.rank_with_reasons(prefs, history, opts["uid"], k) if p[0] not in hidden]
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
