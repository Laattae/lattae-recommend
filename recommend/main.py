import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

from recommend.api.routes import router
from recommend.catalog import CatalogSource, MixedCatalogSource
from recommend.settings import Settings

log = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(application: FastAPI):
    register_v3_ranker(application)  # train + register v3 from DB logs (best-effort)
    yield


app = FastAPI(title="lattae-recommend", version="0.1.0", lifespan=_lifespan)
app.include_router(router)

# Optional trained v3 ranker. Built from logs + catalog and registered by register_v3_ranker()
# at startup. None in environments without training data -> API falls back to v2.
app.state.v3_ranker = None

# Server-side catalog for requests without items (None when CATALOG_URL is not configured).
_settings = Settings()
app.state.catalog = (
    CatalogSource(_settings.catalog_url, _settings.catalog_ttl_seconds) if _settings.catalog_url else None
)
if app.state.catalog is not None and _settings.youtube_catalog_url:
    app.state.catalog = MixedCatalogSource(
        app.state.catalog, _settings.youtube_catalog_url, _settings.catalog_ttl_seconds
    )


def _build_v3_ranker(settings: Settings, catalog_source):
    """Train a V3Ranker from DB logs + the server catalog. Returns None (serve v2) when it is
    not configured or there is nothing to train on, so serving never depends on a database."""
    if not settings.v3_training_enabled:
        return None
    if catalog_source is None:
        log.info("v3 training enabled but no catalog configured; serving v2 only")
        return None
    from recommend.eval.datasets import load_from_postgres
    from recommend.pipeline.v3 import V3Ranker

    runs, events = load_from_postgres(settings.database_url)
    if not runs or not events:
        log.info("v3 training: no logs found (runs=%d events=%d); serving v2 only", len(runs), len(events))
        return None
    catalog = catalog_source.get()
    now = time.time() * 1000.0  # ms epoch, matching freshness()/_parse_date_ms
    ranker = V3Ranker(catalog.items, catalog.stocks, runs, events, now=now)
    log.info("v3 ranker trained: runs=%d events=%d catalog=%d", len(runs), len(events), len(catalog.items))
    return ranker


def register_v3_ranker(application: FastAPI) -> bool:
    """Best-effort: train and register the v3 ranker. Any failure leaves v2 serving.

    When training is disabled, leaves app.state.v3_ranker untouched (so a ranker injected by
    tests or an external loader survives)."""
    if not _settings.v3_training_enabled:
        return False
    try:
        ranker = _build_v3_ranker(_settings, application.state.catalog)
    except Exception:  # noqa: BLE001 - serving must survive any training failure
        log.exception("v3 ranker training failed; serving v2 only")
        ranker = None
    application.state.v3_ranker = ranker
    return ranker is not None


def main() -> None:
    import uvicorn

    settings = Settings()
    uvicorn.run(
        "recommend.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
