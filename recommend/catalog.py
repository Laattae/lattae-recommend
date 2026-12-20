"""Server-side feed catalog (the same catalog.json the app and admin read).

Clients no longer have to upload the whole catalog (~575 items, ~0.5 MB of tags) with every
ranking request: when a request omits ``items``, the service ranks over this catalog.

- Fetched over HTTP from ``CATALOG_URL`` (in the cluster: the feed-media service) and cached for
  ``CATALOG_TTL_SECONDS``. Revalidation uses the ETag, so an unchanged catalog costs a 304.
- If a refresh fails, the last good catalog keeps serving (stale but consistent); only when no
  catalog was ever loaded does the service report it unavailable (HTTP 503).
- ``version`` is the SHA-256 of the raw response body, so the client can log which catalog a
  ranking came from.

``MixedCatalogSource`` adds the API's public YouTube snapshot to these native candidates.
External refresh failures drop the external snapshot rather than serving stale publication state.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError

from recommend.feed.types import FeedVideo, StockProfile, stock_from_dict, video_from_dict
from recommend.schemas import StockModel, VideoModel

log = logging.getLogger(__name__)

MAX_BYTES = 32 * 1024 * 1024


class CatalogUnavailable(RuntimeError):
    """No catalog has been loaded yet and the source could not be read."""


@dataclass(frozen=True)
class Catalog:
    version: str
    items: list[FeedVideo]
    stocks: list[StockProfile]


@dataclass(frozen=True)
class FetchResult:
    status: int  # 200 or 304
    body: bytes = b""
    etag: str | None = None


Fetcher = Callable[[str, str | None], FetchResult]


def http_fetch(url: str, etag: str | None, timeout: float = 10.0) -> FetchResult:
    headers = {"Accept": "application/json", "User-Agent": "lattae-recommend"}
    if etag:
        headers["If-None-Match"] = etag
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError("catalog exceeds size limit")
            return FetchResult(200, body, response.headers.get("ETag"))
    except urllib.error.HTTPError as error:
        if error.code == 304:
            return FetchResult(304, etag=etag)
        raise


def parse_catalog(body: bytes) -> Catalog:
    """Validate the catalog shape and convert it to domain objects once per refresh."""
    data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("catalog must be an object with an items array")
    try:
        items = [video_from_dict(VideoModel.model_validate(v).model_dump()) for v in data["items"]]
        stocks = [stock_from_dict(StockModel.model_validate(s).model_dump()) for s in data.get("stocks") or []]
    except ValidationError as error:
        raise ValueError(f"invalid catalog entry: {error.error_count()} error(s)") from error
    ids = [video.id for video in items]
    if len(set(ids)) != len(ids):
        raise ValueError("catalog has duplicate item ids")
    return Catalog(version=hashlib.sha256(body).hexdigest(), items=items, stocks=stocks)


class CatalogSource:
    def __init__(
        self,
        url: str,
        ttl_seconds: float = 60.0,
        fetch: Fetcher | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.url = url
        self.ttl = ttl_seconds
        self._fetch = fetch or http_fetch
        self._clock = clock
        self._lock = threading.Lock()
        self._catalog: Catalog | None = None
        self._etag: str | None = None
        self._checked_at = float("-inf")

    def get(self) -> Catalog:
        with self._lock:
            if self._catalog is not None and self._clock() - self._checked_at < self.ttl:
                return self._catalog
            try:
                result = self._fetch(self.url, self._etag if self._catalog else None)
                if result.status == 304 and self._catalog is not None:
                    pass
                else:
                    self._catalog = parse_catalog(result.body)
                    self._etag = result.etag
                self._checked_at = self._clock()
            except Exception as error:  # network, HTTP, JSON or schema errors
                if self._catalog is None:
                    raise CatalogUnavailable(f"catalog could not be loaded: {type(error).__name__}") from error
                # Keep serving the last good catalog; retry after another TTL instead of on every request.
                log.warning("catalog refresh failed, serving cached version: %s", type(error).__name__)
                self._checked_at = self._clock()
            return self._catalog


class MixedCatalogSource:
    """Add only currently public YouTube candidates to the native catalog.

    The external snapshot is memory-only and expires after a TTL. Unlike the native
    catalog, external entries are dropped on refresh failure to avoid keeping videos
    which may have been hidden or withdrawn by the API.
    """

    def __init__(
        self,
        native: CatalogSource,
        youtube_url: str,
        ttl_seconds: float = 60.0,
        fetch: Fetcher | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._native = native
        self._youtube_url = youtube_url
        self._ttl = ttl_seconds
        self._fetch = fetch or (lambda url, etag: http_fetch(url, etag, timeout=2.0))
        self._clock = clock
        self._lock = threading.Lock()
        self._youtube: Catalog | None = None
        self._checked_at = float("-inf")

    def get(self) -> Catalog:
        native = self._native.get()
        with self._lock:
            if self._clock() - self._checked_at >= self._ttl:
                try:
                    result = self._fetch(self._youtube_url, None)
                    if result.status != 200:
                        raise ValueError("public YouTube catalog requires a complete response")
                    data = json.loads(result.body)
                    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
                        raise ValueError("public YouTube catalog requires an items array")
                    for item in data["items"]:
                        video_id = item.get("youtubeVideoId") if isinstance(item, dict) else None
                        if (not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id)
                            or item.get("provider") != "youtube" or item.get("id") != "youtube-" + video_id
                            or item.get("articleId") != "youtube:" + video_id):
                            raise ValueError("public YouTube video identity is invalid")
                    self._youtube = parse_catalog(result.body)
                except Exception as error:
                    self._youtube = None
                    log.warning("public YouTube catalog unavailable; native candidates only: %s", type(error).__name__)
                self._checked_at = self._clock()
            if self._youtube is None:
                return native
            native_ids = {video.id for video in native.items}
            items = native.items + [video for video in self._youtube.items if video.id not in native_ids]
            version = hashlib.sha256((native.version + ":" + self._youtube.version).encode()).hexdigest()
            return Catalog(version=version, items=items, stocks=native.stocks)
