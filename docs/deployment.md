# Deployment

## Baseline

CricAtlas is packaged for local laptop hosting first. The official full-stack path is Docker Compose:

1. Copy `.env.example` to `.env`
2. Place the approved shared cricket file at `data/cricket_all.duckdb`
3. Run:

```bash
docker compose up --build
```

`backend` reads the shared file and serves the API on port `8000`.
`frontend` serves the Next.js app on port `3000`.

## Environment Variables

- `APP_ENV`: app mode, usually `development`
- `MULTIFORMAT_DUCKDB_PATH`: path to the prepared cricket file
- `GEMINI_API_KEY`: optional Gemini API key for grounded external context
- `GEMINI_PRO_MODEL` selects the Pro model for all live Gemini calls. It defaults to `gemini-3.1-pro-preview`. The app logs a warning when an older model setting disagrees.
- `BACKEND_INTERNAL_URL`: the one internal URL the Next.js `/api` proxy uses to reach the CricAtlas API (local default `http://127.0.0.1:8000`, `http://backend:8000` in Compose)
- `NEXT_PUBLIC_API_BASE_URL`: optional explicit public backend for browser calls; leave blank for same-origin proxy mode

## Browser Routing Policy

- **Browser requests** go to the same-origin `/api/...` proxy served by
  Next.js, in local and deployed use alike. The only exception is an explicitly
  set `NEXT_PUBLIC_API_BASE_URL`. There is no guessed fallback host, so a
  service that happens to listen on port 8000 never receives CricAtlas browser
  requests.
- **The server-side proxy** forwards to `BACKEND_INTERNAL_URL`. It accepts only
  responses carrying the CricAtlas `x-cricatlas-backend` header.
  - If nothing answers there, the proxy returns HTTP 502 saying "CricAtlas
    backend is unavailable".
  - If a different service answers there, it returns the same HTTP 502,
    naming the configured URL.
- Policy source: `frontend/src/lib/backend-routing.ts`.

## Local Development Without Docker

Backend:

```bash
conda activate odi-analyst-workbench
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Frontend:

```bash
cd frontend
npm run dev
```

The frontend now defaults to same-origin API proxying through Next.js, so LAN/browser access does not depend on browser-side `127.0.0.1` API calls.

## Notes

- The prepared DuckDB stays outside Git. See [Nightly cricket refresh](nightly-cricket-refresh.md).
- The hosted Streamlit demo is separate from the full Next.js application; see
  [streamlit-deployment.md](streamlit-deployment.md).
