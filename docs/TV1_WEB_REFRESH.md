# TV1: Web-based operational refresh

This patch adds a bounded **web-only** refresh path. It does not retrain the model,
recreate the four TSV.GZ files, or download official IMDb datasets in web mode.
The existing catalog may still contain original TSV-sourced records; do not
relabel it as entirely web-sourced. The old exporter remains available for TV2.

## Apply and check

Apply the accompanying Git patch to `feat/tv1-imdb-web-crawler` after the prior
Ruff correction. It modifies TV1 ingestion code and adds offline tests. No
configuration, model, dataset, credentials, or generated logs are included.

## Snapshot (one execution)

Use the **same absolute DuckDB path as TV5**. In PowerShell, set `$db` to that
path, for example `$db = 'C:\path\to\movierating.duckdb'`. Do not blindly use
an example DB or create a second DB. Confirm source permission before running.

```powershell
python -m movierating.ingestion.snapshot_job --db-url $db --authorized --visible --interactive-verification --limit 5
```

The CLI now defaults to `--source web`. It selects distinct `predictions.tconst`
with the oldest/missing live detail observation, due according to UTC date and
`--interval-days` (default 1). Each run is capped (default 20, maximum 100).
A fresh run directory contains `details.jsonl`, crawler checkpoint and
`report.json`. The existing web storage layer ingests valid movie metadata,
credits, provenance and exact rating/vote observations. Missing or abbreviated
votes do not create a rating snapshot. Unrated movies can still be ingested.
It uses actual observation dates, no historical backdating. Existing daily
snapshot PK prevents duplicate rows for a title/date. Partial results can be
stored, while blocked/incomplete runs return nonzero and stop. Successful
observations from the same day are skipped by the periodic selector.

This is a **one-shot job** suitable for an external scheduler. To automate it,
configure Windows Task Scheduler or a service owner to launch the command with
an absolute Python executable, repo working directory and same DB path, without
`--visible --interactive-verification`. Start at a low limit and run serially.
Do not configure unattended retries around an access block; resolve permission
or use an approved source. There is no installed scheduler in this patch.
DuckDB does not support arbitrary concurrent multi-process writers; coordinate
with TV5 (same process or maintenance window), not a second simultaneous writer.
A permanently failing title can remain due and require operator review.

Legacy compatibility: the Python `run_rating_snapshot_job` remains the TSV
implementation for existing callers/tests. The CLI legacy mode is explicit:
`--source tsv` (download) or `--no-download` (local existing TSV). New callers
should use `imdb_web_refresh.run_web_snapshot_job`.

## Refresh a known IMDb title / enrich people

```powershell
python -m movierating.ingestion.imdb_web_refresh --db-url $db --authorized --visible --interactive-verification --id tt15398776 --person-limit 5
```

`--id` may repeat, up to 100 distinct IDs. Person enrichment is optional,
bounded, and limited to the first director, first writer and first three cast
per movie; it skips people already having both birth year and profession.
Unknown fields remain null; a missing new value does not erase existing data.
Movie refresh preserves existing profession values against inferred credit
roles. Actual person page observations are stored in `persons.jsonl` in the run
folder. Person provenance is in the raw log; `people_raw` has no provenance
column. Snapshot runs do not recrawl people by default.

## TV5 cache-first lookup

`fetch_movie_ondemand` retains its existing contract and has opt-in arguments
`allow_web=True, web_authorized=True`. It queries DuckDB first. For cache miss
with a valid exact IMDb ID, it invokes web refresh and retries the DB lookup.
A successful result returns `from_cache=False` and latest movie metadata source.
For cached rows without source provenance the legacy default is retained for
compatibility; this is not proof of TSV origin. Historical as-of misses are
not filled with current web data. Title-only misses still raise
`MovieNotFoundError` (no fuzzy or automatic title resolution in this patch).

Alternatively enable exact-ID fallback for TV5's existing calls by setting the
following environment variables **in the process launching TV5**, only when
permission is confirmed and after testing with a shared database:

```powershell
$env:IMDB_WEB_ONDEMAND = '1'
$env:IMDB_WEB_AUTHORIZED = '1'
```

The fallback uses headless mode without human verification and may fail when
IMDb blocks access. It is synchronous and can take time; TV5 should provide
appropriate timeout/error handling before enabling it. No queue, UI changes,
background daemon, stale-cache refresh on reads, or new title discovery scheduler
is included. The existing Search Crawler/batch runner can still be used for
incremental discovery with an appropriate date range and per-run checkpoint.
A new live movie with partial metadata is not evidence that the trained model's
291-dimensional feature pipeline is fully integrated. TV2/TV3/TV5 must verify
inference feature parity independently. TV1 does not retrain any model.
