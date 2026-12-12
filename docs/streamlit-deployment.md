# Streamlit demo deployment

The Streamlit demo is a separate presentation layer for free, link-based
testing. It imports the existing CricAtlas analytics and chat services. It does
not replace or modify the Next.js frontend.

## Local preview

Create the local environment once, then run the preview through that environment:

```bash
conda env create -f environment.local.yml
conda run --no-capture-output -n odi-analyst-workbench streamlit run streamlit_app.py
```

Ask Atlas always shows the microphone and uses Whisper Base by default. To use
Whisper Large v3 Turbo for local voice input, start Streamlit with:

```bash
CRICATLAS_LOCAL_VOICE=1 conda run --no-capture-output -n odi-analyst-workbench streamlit run streamlit_app.py
```

In Ask Atlas, record a short question with the microphone in the chat box and
submit the recording to transcribe it. The text appears in the chat box for
review and editing before you send the question. Ask Atlas uses its local cricket
records to correct clear name and cricket-term matches. The draft lists changes
and shows choices when a match is uncertain. The first recording loads Whisper
and downloads the selected model if needed. Audio is transcribed on the
computer running Streamlit.

On Apple Silicon, add `CRICATLAS_VOICE_DEVICE=mps` to use the Apple GPU with
CTranslate2 4.9.1 or later. If the GPU model cannot start, the app uses the CPU.
For English questions, set `CRICATLAS_VOICE_LANGUAGE=en` to skip automatic
language detection. Leave it unset to keep automatic detection.

If `odi-analyst-workbench` is already active, `streamlit run streamlit_app.py`
starts the same preview. If the environment predates voice support, update it
with `conda env update -f environment.local.yml`.

If the local DuckDB already exists, no download occurs.

## Test Ask Atlas ranking controls (#58)

Open `http://localhost:8501`, choose **Ask Atlas**, and start a **New analysis**.

1. Ask: **Who has the highest batting strike rate in powerplay against pace in 2023?**
   The result should show a default minimum of **60 balls faced**, a sort column,
   a direction, and **Apply** / **Reset** buttons.
2. Select **Matches**, enter **5**, and press **Apply**. Every displayed
   player must have at least five distinct ODIs within the original filters.
   The caption and answer should say five matches; the table and chart should
   contain the same players in the same order.
3. Select **Runs Scored** and **Ascending**, then apply. The lowest qualifying
   run total should appear first, the headline should name Runs Scored and say
   "lowest first", and the chart should plot Runs Scored. Switch to
   **Descending** and apply; the highest qualifying run total should now lead.
   This recalculates the full ranking before selecting the top rows.
4. Enter **1000000** and apply. Expect a clear no-qualifying-results error with
   no old answer, table, or chart. The error must survive unrelated reruns.
5. Press **Reset**. Expect the original result and controls, including
   60 balls faced and batting strike rate descending, with the error cleared.
   Entering **0** and applying explicitly removes the minimum.
6. Start a new analysis and ask: **Which bowler has the best death-over economy
   in 2023?** Repeat the sample and sort checks. Bowling must offer **Legal
   balls** and **Matches**; wides and no-balls do not count as legal balls.
7. Start a new analysis and ask: **Who has the highest strike rate in powerplay
   against pace in 2023?** Answer the metric clarification with **first**
   (batting). Apply a new minimum and sort. The original powerplay, pace, and
   2023 filters must remain in effect. A venue in the original question must
   also remain in effect.

Use the form's **Apply** button to change the full ranking. Clicking a
table header only sorts the rows already displayed. Reset restores the initial
answer's qualification and sort; an explicitly requested original threshold is
preserved as that answer's reset value.

Run the automated regression checks in the project environment:

```bash
conda run --no-capture-output -n odi-analyst-workbench python -m pytest tests/streamlit/test_issue_58_ranking_controls.py -q
```

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the entrypoint to `streamlit_app.py`.
4. For the existing site, keep its current Streamlit address.
5. In **Advanced settings → Secrets**, set a Gemini key if needed. Set
   `CRICATLAS_RECORDS_GIT_REPOSITORY` to the private snapshot repository in
   `owner/repository` form. Set `CRICATLAS_RECORDS_GIT_KEY` to its read-only
   deploy key. For a file already on the host, use `MULTIFORMAT_DUCKDB_PATH`.
6. Deploy once the approved records are available.

The hosted Ask Atlas microphone uses Whisper Base and downloads the model on
the first recording. The microphone is available without adding a voice setting
to the app's Streamlit secrets.

The first start on a fresh host downloads and verifies the prepared file. Later
starts reuse it while the host retains that file.

The private repository's `main` branch holds `manifest.json` and the ordered
`records-aa`, `records-ab`, and subsequent parts of the gzip archive. Keep each
part below GitHub's file size limit. Publish all parts and the manifest in one
commit. The app checks the combined archive and the database before it installs
the file. To test a new snapshot on a host that already has the old file, set
`MULTIFORMAT_DUCKDB_PATH` to a new file path before the restart.

## All-format records on the website

Chat and all four explorers use the same prepared cricket file.
`MULTIFORMAT_DUCKDB_PATH` can point to an existing approved copy.
For a fresh host, the download manifest must point to a snapshot that includes
the men's ODI tables. The tracked download manifest describes an older
snapshot and must be replaced with an approved version before switching the
public website. The host checks the download and uses the file read-only.

When a prepared file appears or changes, the app refreshes its saved services
using the file location, modification time and size.

## Protected Vercel preview

The preview stages the committed Streamlit app with
`python -m scripts.stage_vercel_preview`. Give the CricAtlas Preview
environment the approved HTTPS download address in
`CRICATLAS_PREVIEW_RECORDS_URL`, the gzip checksum in
`CRICATLAS_PREVIEW_RECORDS_SHA256` and the unpacked file size in
`CRICATLAS_PREVIEW_RECORDS_BYTES` as build settings. A private Vercel Blob
store connected to Preview lets the build use Vercel's temporary credentials.
A time-limited HTTPS download address works too. Keep it private if it grants
access by itself. The build verifies the archive and bundles the unpacked file
with the app. It also packages Whisper Base so voice can start without fetching
the model while someone waits for a transcript. Vercel's larger Python package
support is required for this full preview.

For a public Vercel release, connect the private Blob store to the Production
environment with Vercel OIDC. Set the approved archive address, checksum and
unpacked size in `CRICATLAS_RECORDS_URL`, `CRICATLAS_RECORDS_SHA256` and
`CRICATLAS_RECORDS_BYTES`. The app serves the Streamlit interface on the
production domain. The archive remains in the private store. The build removes
the source commentary from the database it packages with the public app.

Chat uses database rules first. When a Gemini key is configured, unanswered
questions can go to AI investigation. It uses the same `GEMINI_PRO_MODEL`
as the rest of the app. Set `MULTIFORMAT_INVESTIGATION_ENABLED=false` to
turn investigation off. AI requests use a
45-second request timeout and a two-minute investigation budget; rate-limit
errors return promptly instead of triggering repeated waits. Offline captures
can be replayed with `MULTIFORMAT_INVESTIGATION_OFFLINE=true`.

## Secrets

Never commit `.streamlit/secrets.toml`. Store the Gemini key only in
Streamlit's private Secrets panel:

- `GEMINI_API_KEY`

The demo can run without Gemini, but interpretation and narrative quality will
be reduced. Use a dedicated Gemini project with the intended spending cap.

## Product boundary

The Streamlit app includes the shared database-backed chat plus Player,
Compare, Matchup, and Venue explorers for invited testing. The explorers use
the same repository and analytics services as the Docker/Next.js application.
