# Nightly cricket refresh

The existing cricket database stays in use until a replacement has passed the
same scorecard and delivery checks as the current build. The nightly workflow
can check public downloads now. The complete rebuild also needs privately held
line and length files and an approved place to serve the rebuilt database.

## What runs

- The workflow has a manual **Run workflow** button and a schedule for 23:20
  Europe/Berlin, including daylight saving time. To enable the scheduled jobs,
  set the repository variable `CRICKET_REFRESH_ENABLED` to `true`. GitHub can
  start scheduled jobs late.
- The GitHub-hosted job checks Cricsheet's full match archive and both player
  register files. It also checks TigZig's international and IPL data against
  the earlier download. Only the checksums go into GitHub's cache. An empty
  cache gives the job a new starting point.
- Corrections to a match count as changes even when its ID and date stay the
  same. Repacking identical Cricsheet files into a ZIP or changing the order
  of identical TigZig rows does not trigger a rebuild.
- Cricsheet supplies the scores and the broader league coverage. The existing
  build uses TigZig to double-check shared scores and ball counts. The build
  continues to use ESPN-style ODI data, AUCB and odata for line and length.

[GitHub Actions schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onschedule) ·
[Cricsheet match downloads](https://cricsheet.org/downloads/) ·
[Cricsheet player register](https://cricsheet.org/register/) ·
[TigZig download documentation](https://api.tigzig.com/redoc)

## Full rebuild on a private machine

Git tracks the URL and checksums for the existing prepared cricket database.
The files used to build it are outside Git. The local AUCB and odata entries
point to CSV exports on the owner's machine, and the ESPN-style input is a
separate prepared ODI DuckDB file. A GitHub-hosted job cannot read any of these
local files. There is no approved download configured for the AUCB and odata
exports. With today's frozen exports, the refresh can add scores for new
matches while line and length will remain limited to the matches in the exports.

On a private machine, use regular copies of `aucb_bbb.csv`, `odata_full.csv`,
`odi_analytics.duckdb` and the last checked `cricket_all.duckdb`. Run the following
from the repository root with a private output directory and ample temporary
disk space. The temporary build copies the CSVs and creates intermediate tables.

```bash
python -m pip install duckdb==1.5.3 pyarrow==24.0.0
python -m ingestion.app.multiformat.refresh refresh \
  --line-length-dir "$INPUT_DIR" \
  --odi-db "$INPUT_DIR/odi_analytics.duckdb" \
  --baseline-db "$INPUT_DIR/cricket_all.duckdb" \
  --output "$OUTPUT_DIR"
```

This dry run discards its candidate. Add `--keep-local` to retain a successful
version and select it inside the private output directory. Once a local version
is selected, the next run uses it as the baseline and skips the build if all
inputs and build code match. The existing checks are required, plus checks that
the update preserves every previous Cricsheet match and at least 99% of both
line and length records in each existing format, gender, year and source group.
Review a deliberate loss of historical coverage before changing the baseline.

For unattended private builds, the workflow has a job for a **private** GitHub
repository with a trusted self-hosted Linux runner labeled `cricatlas-refresh`.
Keep the checkout and runner away from untrusted pull requests. Give that runner
access to the approved snapshots and set `CRICKET_REFRESH_INPUT_DIR` and
`CRICKET_REFRESH_OUTPUT_DIR` to its private directories. Enable the job by
setting `CRICKET_REFRESH_PRIVATE_BUILD` to `true` in that private repository.
The private runner checks the public downloads itself.
Scheduled private runs retain successful versions. A manual private run is a
dry run by default. Select **Keep a validated version on the private runner**
to retain its candidate. The public repository cannot use this job. Private
inputs and built databases stay on disk and are omitted from GitHub Actions
artifacts. GitHub does not charge for a standard runner in the public repo or
for using an existing self-hosted runner in the private repo.
[GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage)

## Dataset format for the website

Each successful private build writes `versions/<version>/cricket_all.duckdb`,
`cricket_all.duckdb.gz` and `manifest.json`. Both files contain the same database.
The workflow moves `current.json` only after both versioned files and their
manifest are in place. Old versions stay available so a request can finish using
the version it started with. A failed download, build, validation or pointer
write keeps the old selection.

`current.json` has `manifest_version: 1` and the dataset `version`. Resolve its
`database_url` and `url` relative to the location of `current.json`.
`database_url` leads to the raw database for partial HTTP reads, and `url` leads
to the gzip for a full download. Use `database_sha256` and `database_bytes` to
verify the complete raw file, or `sha256` and `compressed_bytes` for the gzip.
The reader needs to pick one version for the duration of a request.

Public serving still needs approval for the data from AUCB and odata. The full
database includes source commentary as well as line, length and derived data.
A public copy requires permission covering those fields or a reviewed public
projection. The serving location also needs to demonstrate that byte ranges
work with the Vercel reader. Only after both conditions are met can the website
select this new manifest instead of its existing prepared download.
[DuckDB remote database documentation](https://duckdb.org/docs/stable/guides/network_cloud_storage/duckdb_over_https_or_s3)

## Test one file for all formats

The shared build now prepares the records the existing men's ODI questions
and explorers expect. They are derived from the same shared deliveries, with
historical player display names and match details matched by ID. The old file
is used as a build input for those details, never opened by the single-file app.

Set `MULTIFORMAT_DUCKDB_PATH` to the checked file on a private preview. The
Streamlit screens and API open that file for every format. On a fresh
Streamlit host, set `CRICATLAS_RECORDS_MANIFEST` to the approved download
manifest. The previously published download predates the men's ODI tables.
Keep the public app on its current release until the saved questions,
scorecards and explorer checks have been reviewed. To compare saved answers
without a model call, use `python -m scripts.replay_odi_store_comparison`.
