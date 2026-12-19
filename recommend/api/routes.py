from fastapi import APIRouter

from recommend.feed.ranking import recommend
from recommend.feed.types import (
    history_from_dict,
    preferences_from_dict,
    stock_from_dict,
    video_from_dict,
)
from recommend.schemas import RankedItem, RecommendRequest, RecommendResponse

router = APIRouter()

# Must match lattae-app src/feed/evaluation.ts ALGORITHM_VERSION so logged runs line up.
ALGORITHM_VERSION = "tag-affinity-v2"


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/feed/recommendations", response_model=RecommendResponse)
def feed_recommendations(request: RecommendRequest) -> RecommendResponse:
    """Server-side feed ranking (port of the client ranker). Given the candidate catalog,
    the user's preferences/history and session options, returns the ranked slate."""
    payload = request.model_dump()
    items = [video_from_dict(v) for v in payload["items"]]
    by_id = {v.id: v for v in items}
    opts = payload["options"]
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

    return RecommendResponse(
        algorithmVersion=ALGORITHM_VERSION,
        items=[
            RankedItem(
                feedId=row.video.id,
                articleId=row.video.article_id,
                position=position,
                score=row.score,
                reasons=row.reasons,
                exploration=row.exploration,
            )
            for position, row in enumerate(ranked)
        ],
    )
