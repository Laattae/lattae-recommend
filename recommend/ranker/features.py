"""Feature extraction shared by v3 training and serving.

Features: [cf_score, tag_affinity, freshness, position]. Keeping one extractor for both
train and serve avoids training/serving skew.
"""

from __future__ import annotations

import math

from recommend.feed.ranking import DAY, _parse_date_ms, _theme_of
from recommend.feed.types import FeedPreferences, FeedVideo


def tag_affinity(preferences: FeedPreferences, video: FeedVideo) -> float:
    """Fraction of the item's news tags whose theme matches the user's selected themes."""
    if not video.news_tags:
        return 0.0
    selected = {_theme_of(k) for k in preferences.keywords}
    if not selected:
        return 0.0
    hits = sum(1 for tag in video.news_tags if _theme_of(tag.label) in selected)
    return hits / len(video.news_tags)


def freshness(video: FeedVideo, now: float) -> float:
    published = _parse_date_ms(video.published_at)
    if published is None:
        return 0.0
    age = max(0.0, now - published)
    return math.exp(-age / (7 * DAY))


def extract(
    cf_score: float, preferences: FeedPreferences, video: FeedVideo, now: float, position: int
) -> list[float]:
    return [cf_score, tag_affinity(preferences, video), freshness(video, now), position / 10.0]
