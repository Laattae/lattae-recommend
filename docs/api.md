# API

- `GET /health` → `{"status": "ok"}`
- `POST /feed/recommendations` → server-side feed ranking. Body: `{items, stocks, preferences, history, options}` (see `recommend/schemas.py`). Returns the ranked slate with `algorithmVersion`.
  - **Server catalog**: omit `items` and the service ranks over `CATALOG_URL` (the same `catalog.json` the app and admin read), cached for `CATALOG_TTL_SECONDS` with ETag revalidation. A failed native refresh keeps the last good native catalog; if none was ever loaded the endpoint returns 503.
  - **YouTube candidates**: also set `YOUTUBE_CATALOG_URL` to `http://lattae-api:8080/api/feed/youtube` in the cluster. Public YouTube candidates are combined with the native catalog before v2 ranking, so reels do not silently lose external videos when using server recommendations. This endpoint already applies publication and playback policy; the recommender needs no YouTube API key. The memory-only external snapshot shares the catalog TTL (60 seconds by default). A successful empty response removes previously public videos, and a failed or malformed refresh drops external candidates while retaining native recommendations. `catalogVersion` identifies the combined snapshot. Hidden IDs are excluded from both sources before ranking.
  - `options.excludeFeedIds` removes feed ids (operator-hidden videos) before ranking.
  - In production lattae-api calls this from `POST /api/me/feed/ranking` with the user's uid from the Firebase token; the service has no ingress (Infra `deploy/k8s/lattae/templates/recommend.yaml`).
- `GET /docs` → interactive OpenAPI docs
