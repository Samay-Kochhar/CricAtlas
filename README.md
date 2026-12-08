# CricAtlas

Evidence-first cricket analysis workbench for every format: Tests, ODIs, T20Is,
leagues, The Hundred and domestic cricket, men's and women's.

- **Database is the truth.** Ball-by-ball data is loaded into DuckDB and all
  statistics come from there.
- **Gemini assists, it does not decide.** It handles query interpretation,
  grounded external context, narrative wording, and follow-up suggestions — never
  the numbers.
- **Workbench, not a chatbot.** Hybrid chat + structured evidence views, charts,
  player/venue explorers, and browser-local sessions (no auth, no server DB).

> **New here / taking over the project?** Start with **[HANDOFF.md](HANDOFF.md)**.
> The full architecture and roadmap live in **[docs/plan.md](docs/plan.md)**.

## Current Status
- The app runs end-to-end, but several question families are still partial or experimental.
- Comparisons and contextual follow-ups are not yet product-ready.
- See [Product Readiness](docs/product-readiness.md) for the current user-facing support status.
- The app answers ODI questions with database-first truth.
- A multi-format database (Tests, ODIs, T20Is, IPL and other T20 leagues, The Hundred,
  county and domestic cricket, men's and women's) is built separately into
  `data/cricket_all.duckdb`, with line and length attached where the sources record them.
  See [Data sources](docs/data-sources.md) and [Data coverage and limitations](docs/data-coverage.md).
  The Streamlit app's four explorers (Player, Compare, Matchups, Venue) each start with a
  Gender / Format / Competition selector; the Men/Women choice is shared by all four. Formats
  are ODI, Test, T20I, other international T20s, T20 franchise leagues, T20 domestic,
  The Hundred, List A and First-class, following the ICC's official status of each match
  (see [Data coverage](docs/data-coverage.md) for the rules and which competitions are held).
  The existing men's ODI screens, the other format selections, chat and the API read
  the same prepared cricket file. Wagon wheels appear when shot directions are recorded.

---

## Run it now (local, no Docker)

This is the quickest way to run it on your own machine.

### 0. Get the dataset
`data/cricket_all.duckdb` stays outside Git. Place an approved build of the
shared records, including the men's ODI tables, at:

```text
data/cricket_all.duckdb
```

### 1. Create the Conda environment
```powershell
conda env create -f environment.local.yml
conda activate odi-analyst-workbench
```

### 2. Install frontend dependencies
```powershell
cd frontend
npm install
cd ..
```

### 3. (Optional) Configure environment variables
For a **local run you do NOT need a `.env` file** — the backend defaults are
correct (`MULTIFORMAT_DUCKDB_PATH` defaults to `data/cricket_all.duckdb`, and a missing
Gemini key just disables grounding/narrative; database answers still work).

Only create one if you want Gemini features:
```powershell
copy .env.example .env
# then open .env and set:
#   GEMINI_API_KEY=your_key_here
```
See [docs/deployment.md](docs/deployment.md) for every variable.

See [Nightly cricket refresh](docs/nightly-cricket-refresh.md) for how the
shared records are prepared.

### 4. Run both services

The launcher works from a normal shell as long as the named Conda environment
exists. It deliberately uses Python and Node.js from `odi-analyst-workbench`
instead of similarly named tools from Conda `base`, then starts and stops the
backend and frontend together:

```powershell
python scripts/run_local.py
```

Open `http://localhost:3000`. Health check: `http://localhost:8000/health`.

To run the services separately, use the following commands.

### 5. Run the backend (terminal 1)
```powershell
conda run --no-capture-output -n odi-analyst-workbench python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
Health check: open `http://localhost:8000/health`.

### 6. Run the frontend (terminal 2)
```powershell
cd frontend
npm run dev
```
Open `http://localhost:3000`.

### Copy-paste summary (local)
```powershell
# 0. Place the approved data/cricket_all.duckdb first, then:
conda env create -f environment.local.yml
conda activate odi-analyst-workbench
cd frontend; npm install; cd ..
# both services:
python scripts/run_local.py
```

---

## Run with Docker (full stack)

For Docker the `.env` file **is required** — `docker compose` reads it.

```powershell
copy .env.example .env
# Place the approved data/cricket_all.duckdb first.
# Add GEMINI_API_KEY if you want Gemini narrative and interpretation.
docker compose up --build
```

The compose stack:
1. `backend` reads the shared records and serves the API on port `8000`
2. `frontend` serves the Next.js app on port `3000`

Open `http://localhost:3000`.

---

## Share and contribute

- **Open-source development:** start with [CONTRIBUTING.md](CONTRIBUTING.md).
- **Data setup:** see [Nightly cricket refresh](docs/nightly-cricket-refresh.md).
- **Free hosted demo:** `streamlit_app.py` reuses the Python analytics engine
  without replacing the Next.js product UI; see
  [Streamlit deployment](docs/streamlit-deployment.md).
- **Licence:** CricAtlas code is available under the [MIT License](LICENSE).

---

## Open it from your phone (same Wi-Fi)

Find your laptop's LAN IP (`ipconfig` → IPv4, e.g. `192.168.1.42`) and open
`http://192.168.1.42:3000` on your phone. Full instructions and troubleshooting:
[docs/lan-usage.md](docs/lan-usage.md).

---

## Environment variables

| Variable | Required? | Purpose |
|----------|-----------|---------|
| `APP_ENV` | no | App mode, usually `development` |
| `MULTIFORMAT_DUCKDB_PATH` | optional | Path to the prepared cricket file. Defaults to `data/cricket_all.duckdb`. |
| `GEMINI_API_KEY` | optional | Enables Gemini interpretation, grounding, and narrative; DB answers work without it |
| `GEMINI_PRO_MODEL` | no | One Gemini Pro model for live requests. Defaults to `gemini-3.1-pro-preview`. |
| `BACKEND_INTERNAL_URL` | no (local) / set in Docker | The one internal URL the Next.js `/api` proxy uses to reach the CricAtlas API; local default `http://127.0.0.1:8000` |
| `NEXT_PUBLIC_API_BASE_URL` | optional | Explicit public backend for browser calls; leave blank so browsers use the same-origin `/api` proxy |

Template: [`.env.example`](.env.example).

---

## Verification

Run verification inside the project environment. If it is not already active,
either run `conda activate odi-analyst-workbench` first or prefix a command with
`conda run -n odi-analyst-workbench`, for example:

```powershell
conda run -n odi-analyst-workbench python -m pytest tests
```

Issue-resolution contracts:
```powershell
python scripts/verify_issues.py
python scripts/verify_issues.py --issue 03 --issue 06
python scripts/verify_issues.py --full
python scripts/verify_issues.py --frontend
```

Backend and ingestion:
```powershell
pytest tests
python tests/evals/run_golden_queries.py
```

Frontend:
```powershell
cd frontend
npm run build
npm run test:e2e:mocked       # fast UI tests; some intercept /api responses
npm run test:e2e:integration  # real browser -> /api proxy -> CricAtlas API, no interception
```

Mocked browser tests are UI evidence only. Backend connectivity is proven by
the integration project. It starts the API on `PLAYWRIGHT_BACKEND_PORT`
(default 8000), using `PLAYWRIGHT_PYTHON` as the interpreter, and points the
proxy's `BACKEND_INTERNAL_URL` at it.

The golden-query set pins down **trust behavior** (unsupported questions must
return `insufficient_evidence`, never invented analysis), not coverage. See
[tests/evals/expected_behaviors.md](tests/evals/expected_behaviors.md).

---

## Stack
- Python + FastAPI + DuckDB
- Next.js (App Router) + TypeScript
- Gemini API for interpretation and grounded external context
- Browser-local session persistence

## Notes
- Men's ODIs have the deepest data (control, wagon wheels, shots); other formats
  show what their data records and state what is missing.
- Database-derived stats are the primary truth source.
- The CSV and generated DuckDB are intentionally not committed. Configure the
  automatic source download or place the CSV in `data/` manually.
- The preferred product name is `CricAtlas`; rename the GitHub repository
  (`Cricket-LLM`) when convenient.
