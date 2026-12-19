"""Server-side port of lattae-app/src/feed/ranking.ts (algorithm ``tag-affinity-v2``).

This is a deliberate line-for-line translation of the client ranker so the server can
reproduce the exact same ordering the client used at decision time. Fidelity is enforced
by golden tests (tests/test_ranking_golden.py) that compare this output against the real
TypeScript implementation run over shared fixtures.

Porting notes (where JS and Python semantics differ):
- normalize(): JS does value.normalize('NFKC').toLowerCase().replace(/\\s/g,''). We
  replicate the exact JS \\s character set (built from codepoints below; it includes
  U+FEFF, which Python's \\s does not) so whitespace stripping matches byte-for-byte.
- Date.parse(): JS parses ISO-with-'Z' as UTC. We only need parity for the 'Z'-suffixed
  ISO strings the catalog emits; _parse_date_ms handles those.
- Array.sort tie-break uses String.localeCompare. For the ASCII feed ids in use this is
  equal to Python's string ordering; see golden fixtures.
"""

from __future__ import annotations

import math
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone

from recommend.feed.types import (
    FeedPreferences,
    FeedVideo,
    Reaction,
    RankedVideo,
    StockProfile,
)

DAY = 86400000

# Exact JS `\s` character set, built from codepoints to avoid ambiguous literals.
# [ \f\n\r\t\v      -          　 ﻿ ]
_JS_WS_CODEPOINTS = (
    [0x20, 0x0C, 0x0A, 0x0D, 0x09, 0x0B, 0xA0, 0x1680]
    + list(range(0x2000, 0x200A + 1))
    + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF]
)
_JS_WS = re.compile("[" + "".join(re.escape(chr(c)) for c in _JS_WS_CODEPOINTS) + "]")

_INTERESTS: dict[str, str] = {
    "바이오": "바이오·제약",
    "플랫폼": "인터넷·게임",
    "금융": "금융(은행·증권·보험)",
    "철강": "철강·비철",
    "원전": "원전·전력기기",
}


def _normalize(value: str) -> str:
    return _JS_WS.sub("", unicodedata.normalize("NFKC", value).lower())


def _theme_of(value: str) -> str:
    return _normalize(_INTERESTS.get(value, value))


def _age(then: float, now: float) -> float:
    return max(0, now - then)


def _tags_of(video: FeedVideo) -> list:
    return [*video.news_tags, *video.stock_tags]


def _parse_date_ms(value: str | None) -> float | None:
    """Mirror Date.parse for the catalog's ISO-8601 (UTC) timestamps; None on invalid."""
    if not value:
        return None
    try:
        text = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() * 1000
    except ValueError:
        return None


def _now_ms() -> float:
    return time.time() * 1000


@dataclass
class _PoolRow:
    video: FeedVideo
    score: float
    relevance: float
    reasons: list[str]


def update_reaction(
    previous: Reaction | None, video: FeedVideo, action: dict, now: float | None = None
) -> Reaction:
    """Port of updateReaction(). ``action`` mirrors the FeedAction union, e.g.
    {"type": "view", "watchedSeconds": 5} / {"type": "like", "on": True}."""
    if now is None:
        now = _now_ms()
    nxt = (
        Reaction(
            seen_at=previous.seen_at,
            watch_ratio=previous.watch_ratio,
            skipped=previous.skipped,
            liked=previous.liked,
            saved=previous.saved,
            updated_at=previous.updated_at,
        )
        if previous is not None
        else Reaction(updated_at=now)
    )
    nxt.updated_at = now
    kind = action["type"]
    if kind == "view":
        raw = action.get("watchedSeconds")
        seconds = max(0, raw) if isinstance(raw, (int, float)) and math.isfinite(raw) else 0
        nxt.seen_at = now
        nxt.watch_ratio = max(nxt.watch_ratio, min(1, seconds / max(1, video.duration_seconds)))
        nxt.skipped = seconds < 2 and nxt.watch_ratio < 0.1
    else:
        nxt.seen_at = now
        if kind == "like":
            nxt.liked = action["on"]
        elif kind == "save":
            nxt.saved = action["on"]
    return nxt


def recommend(
    items: list[FeedVideo],
    stocks: list[StockProfile],
    preferences: FeedPreferences,
    history: dict[str, Reaction],
    *,
    now: float | None = None,
    exclude: set[str] | None = None,
    limit: float | None = None,
    offset: int = 0,
    recent: list[FeedVideo] | None = None,
) -> list[RankedVideo]:
    if now is None:
        now = _now_ms()
    exclude = exclude or set()

    selected_themes = {_theme_of(k) for k in preferences.keywords}
    holdings: dict[str, float] = {
        h.code: max(0.2, min(1, h.weight / 100)) for h in preferences.holdings
    }
    business: dict[str, float] = {}
    held_themes: set[str] = set()
    behavior: dict[str, float] = {}

    for stock in stocks:
        holding = holdings.get(stock.code)
        if holding is None:
            continue
        for tag in stock.tags:
            business[tag.key] = max(business.get(tag.key, 0), tag.weight * (0.5 + holding * 0.5))
        for theme in stock.news_tags:
            held_themes.add(_theme_of(theme))

    for video in items:
        reaction = history.get(video.id)
        if not reaction:
            continue
        strength = (
            (2 if reaction.liked else 0)
            + (3 if reaction.saved else 0)
            + (1 if reaction.watch_ratio >= 0.8 else 0)
            - (1.5 if reaction.skipped else 0)
        ) * math.exp(-_age(reaction.updated_at, now) / (14 * DAY))
        for tag in _tags_of(video):
            behavior[tag.key] = behavior.get(tag.key, 0) + strength * tag.weight

    seen: set[str] = set()
    pool: list[_PoolRow] = []
    for video in items:
        if video.article_id in seen or video.id in exclude or video.article_id in exclude:
            continue
        seen.add(video.article_id)
        reasons: list[str] = []

        direct = 6 if any(code in holdings for code in video.stock_codes) else 0
        if direct:
            reasons.append("보유 종목 관련 뉴스")

        indirect_matches = sorted(
            (
                (tag, tag.weight * business.get(tag.key, 0))
                for tag in video.stock_tags
                if tag.weight * business.get(tag.key, 0) > 0
            ),
            key=lambda m: m[1],
            reverse=True,
        )
        indirect = min(1, sum(score for _, score in indirect_matches[:3])) * 4
        if indirect_matches:
            reasons.append(f"보유 종목의 {indirect_matches[0][0].label} 관련 뉴스")

        interest = (
            min(
                1,
                sum(
                    tag.weight
                    for tag in video.news_tags
                    if _theme_of(tag.label) in selected_themes
                ),
            )
            * 3
        )
        if interest:
            reasons.append("관심 주제 관련 뉴스")

        held_theme = (
            0.8 if any(_theme_of(tag.label) in held_themes for tag in video.news_tags) else 0
        )
        learned = max(
            -4, min(4, sum(behavior.get(tag.key, 0) * tag.weight for tag in _tags_of(video)))
        )
        if learned > 0.1:
            reasons.append("최근 관심을 보인 주제")

        published = _parse_date_ms(video.published_at)
        freshness = math.exp(-_age(published, now) / (7 * DAY)) if published is not None else 0
        reaction = history.get(video.id)
        exposure = (
            5 * math.exp(-_age(reaction.seen_at, now) / (7 * DAY))
            if (reaction and reaction.seen_at)
            else 0
        )
        relevance = direct + indirect + interest + held_theme + learned
        pool.append(
            _PoolRow(video=video, score=relevance + freshness - exposure, relevance=relevance, reasons=reasons)
        )

    result: list[RankedVideo] = []
    recent_list: list[FeedVideo] = list((recent or [])[-2:])
    requested = 12 if limit is None else limit
    pool_limit = min(len(pool), max(0, int(math.floor(requested))))

    while pool and len(result) < pool_limit:
        exploration = (offset + len(result) + 1) % 5 == 0

        def penalty(video: FeedVideo) -> float:
            total = 0.0
            for previous in recent_list:
                if any(code in previous.stock_codes for code in video.stock_codes):
                    total += 1.5
                if any(
                    any(other.key == tag.key for other in previous.news_tags)
                    for tag in video.news_tags
                ):
                    total += 1
            return total

        def value(row: _PoolRow) -> float:
            return (
                row.score
                - penalty(row.video)
                - (max(0, row.relevance) * 1.2 if exploration else 0)
            )

        # Prefer genuinely different, unseen topics in the exploration slot.
        pool.sort(key=lambda row: (-value(row), row.video.id))
        nxt = pool.pop(0)
        result.append(
            RankedVideo(
                video=nxt.video,
                score=nxt.score,
                reasons=(
                    ["새로운 주제 둘러보기"]
                    if exploration
                    else (nxt.reasons if nxt.reasons else ["새로운 뉴스"])
                ),
                exploration=exploration,
            )
        )
        recent_list.append(nxt.video)
        if len(recent_list) > 2:
            recent_list.pop(0)

    return result
