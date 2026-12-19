from fastapi import FastAPI

from recommend.api.routes import router
from recommend.settings import Settings

app = FastAPI(title="lattae-recommend", version="0.1.0")
app.include_router(router)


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
