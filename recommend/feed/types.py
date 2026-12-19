"""Domain types for the feed recommender, mirroring lattae-app's src/feed/types.ts.

These are plain dataclasses kept deliberately framework-free so the ranking port in
``ranking.py`` stays a pure function (identical to the TypeScript original). The API
layer builds them from validated request payloads via the ``*_from_dict`` loaders, and
the golden tests build them straight from the shared JSON fixtures — one code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeedTag:
    key: str
    label: str
    weight: float
    matches: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FeedVideo:
    id: str
    article_id: str
    stock_codes: list[str] = field(default_factory=list)
    news_tags: list[FeedTag] = field(default_factory=list)
    stock_tags: list[FeedTag] = field(default_factory=list)
    published_at: str | None = None
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class StockProfile:
    code: str
    news_tags: list[str] = field(default_factory=list)
    tags: list[FeedTag] = field(default_factory=list)


@dataclass(frozen=True)
class Holding:
    code: str
    weight: float


@dataclass(frozen=True)
class FeedPreferences:
    holdings: list[Holding] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)


@dataclass
class Reaction:
    seen_at: float = 0.0
    watch_ratio: float = 0.0
    skipped: bool = False
    liked: bool = False
    saved: bool = False
    updated_at: float = 0.0


@dataclass(frozen=True)
class RankedVideo:
    video: FeedVideo
    score: float
    reasons: list[str]
    exploration: bool


# ----- loaders (fixture / request dict -> domain) -----

def _tag(d: dict) -> FeedTag:
    return FeedTag(key=d["key"], label=d["label"], weight=d["weight"], matches=d.get("matches") or [])


def video_from_dict(d: dict) -> FeedVideo:
    return FeedVideo(
        id=d["id"],
        article_id=d["articleId"],
        stock_codes=d.get("stockCodes") or [],
        news_tags=[_tag(t) for t in d.get("newsTags") or []],
        stock_tags=[_tag(t) for t in d.get("stockTags") or []],
        published_at=d.get("publishedAt"),
        duration_seconds=d.get("durationSeconds") or 0.0,
    )


def stock_from_dict(d: dict) -> StockProfile:
    return StockProfile(
        code=d["code"],
        news_tags=d.get("newsTags") or [],
        tags=[_tag(t) for t in d.get("tags") or []],
    )


def preferences_from_dict(d: dict) -> FeedPreferences:
    return FeedPreferences(
        holdings=[Holding(code=h["code"], weight=h["weight"]) for h in d.get("holdings") or []],
        keywords=d.get("keywords") or [],
    )


def reaction_from_dict(d: dict) -> Reaction:
    return Reaction(
        seen_at=d.get("seenAt", 0.0),
        watch_ratio=d.get("watchRatio", 0.0),
        skipped=d.get("skipped", False),
        liked=d.get("liked", False),
        saved=d.get("saved", False),
        updated_at=d.get("updatedAt", 0.0),
    )


def history_from_dict(d: dict) -> dict[str, Reaction]:
    return {k: reaction_from_dict(v) for k, v in (d or {}).items()}
