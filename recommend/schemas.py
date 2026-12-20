"""API request/response models for the feed recommender.

Field names are camelCase to match both the HTTP/JSON contract used by lattae-app and the
``*_from_dict`` loaders in recommend.feed.types — so model_dump() feeds the domain builders
directly, keeping a single code path shared with the golden tests.
"""

from pydantic import BaseModel, Field


class TagModel(BaseModel):
    key: str
    label: str
    weight: float
    matches: list[str] = Field(default_factory=list)


class VideoModel(BaseModel):
    id: str
    articleId: str
    stockCodes: list[str] = Field(default_factory=list)
    newsTags: list[TagModel] = Field(default_factory=list)
    stockTags: list[TagModel] = Field(default_factory=list)
    publishedAt: str | None = None
    durationSeconds: float = 0.0


class StockModel(BaseModel):
    code: str
    newsTags: list[str] = Field(default_factory=list)
    tags: list[TagModel] = Field(default_factory=list)


class HoldingModel(BaseModel):
    code: str
    weight: float


class PreferencesModel(BaseModel):
    holdings: list[HoldingModel] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class ReactionModel(BaseModel):
    seenAt: float = 0.0
    watchRatio: float = 0.0
    skipped: bool = False
    liked: bool = False
    saved: bool = False
    updatedAt: float = 0.0


class OptionsModel(BaseModel):
    now: float | None = None
    limit: int | None = None
    offset: int = 0
    exclude: list[str] = Field(default_factory=list)  # article ids already shown
    # Feed ids never to return (e.g. hidden by operators). Applied before ranking.
    excludeFeedIds: list[str] = Field(default_factory=list)
    recent: list[str] = Field(default_factory=list)
    uid: str | None = None
    abTest: bool = False
    v3Share: float = 0.5


class RecommendRequest(BaseModel):
    # Omit (or send []) to rank over the server-side catalog (CATALOG_URL).
    items: list[VideoModel] = Field(default_factory=list)
    stocks: list[StockModel] = Field(default_factory=list)
    preferences: PreferencesModel = Field(default_factory=PreferencesModel)
    history: dict[str, ReactionModel] = Field(default_factory=dict)
    options: OptionsModel = Field(default_factory=OptionsModel)


class RankedItem(BaseModel):
    feedId: str
    articleId: str
    position: int
    score: float
    reasons: list[str]
    exploration: bool


class RecommendResponse(BaseModel):
    algorithmVersion: str  # the algorithm actually served
    assignedVariant: str  # the A/B assignment (may differ if v3 model not loaded -> fallback)
    items: list[RankedItem]
    # Digest of the server candidate snapshot (combined when YouTube is enabled); None for request items.
    catalogVersion: str | None = None
