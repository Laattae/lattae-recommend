from fastapi import FastAPI

from recommend.api.routes import router
from recommend.catalog import CatalogSource, MixedCatalogSource
from recommend.settings import Settings

app = FastAPI(title="lattae-recommend", version="0.1.0")
app.include_router(router)

# Optional trained v3 ranker. Built offline from logs + catalog and registered here (or in a
# startup hook). None in environments without training data -> API falls back to v2.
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
