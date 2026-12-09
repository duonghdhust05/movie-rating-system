# TV1 → TV2/TV3: web-only integration

This is an additional path, not a replacement of the repository's existing IMDb bulk-data experiment. The original experiment and its metrics remain unchanged. The new notebook consumes data from genuine web observations; it never downloads the official archives as a fallback. Do not use this export to represent the original bulk dataset as a crawl. An output manifest identifies source and input hashes; it is an integrity check, not independent proof of source authenticity.

## Run locally (PowerShell, from repository root)

Install the existing project dependencies and a compatible Chrome/ChromeDriver. Automated requests require source permission; `--authorized` is a confirmation, not a grant of permission. The crawler stops on access denial rather than bypassing it. Use a new folder for each experiment. Never overwrite the original raw-data folder. A small capture is for integration checks; it cannot reproduce prior benchmark scores.

```powershell
$env:PYTHONPATH = "src"
# Use full mode to avoid pilot rating-band selection, but cap the workload.
python -m movierating.ingestion.crawl_imdb_search --authorized --mode full --min-year 2023 --max-year 2025 --max-pages 1 --out data/web_demo/search.csv --checkpoint data/web_demo/search.jsonl --state-path data/web_demo/search.state.json
python -m movierating.ingestion.crawl_imdb_detail --authorized --ids data/web_demo/search.csv --limit 15 --out data/web_demo/detail.jsonl
python -m movierating.ingestion.crawl_imdb_person --authorized --details data/web_demo/detail.jsonl --output data/web_demo/persons.jsonl --limit 40
python -m movierating.ingestion.imdb_notebook_export --details data/web_demo/detail.jsonl --persons data/web_demo/persons.jsonl --output data/export/imdb_web_notebook
```

If there are no person pages observed, do not invent them. A genuinely empty person-observation JSONL is allowed; age and profession remain missing. If a page fails, the person crawler stops and the earlier JSONL records remain; rerun with the same output to skip successes. If no movie meets the explicit movie/non-adult check, export fails rather than assuming unknown adult status is false.

The existing detail crawler still supports DuckDB synchronization. The new **web-only export uses raw movie/person observations rather than the merged database**, because a database movie matching a web ID may still contain official bulk fields. It does not insert new person observations into the existing mixed database. The notebook builds its own DuckDB work tables from these exports. This is a deliberate file-based adapter that leaves existing database logic intact.

## Input contract

Output is a new directory with `title.basics.tsv.gz`, `title.ratings.tsv.gz`, `title.principals.tsv.gz`, `name.basics.tsv.gz`, and `source_manifest.json`. Headers match the columns actually read by the supplied notebook (16 distinct columns; **not** all official archive columns). Delimiter TAB, UTF-8, Gzip, null sentinel `\N`, no CSV quoting. Movie/person identifiers deduplicated by latest observed timestamp. Unknown birth years and professions remain missing. Exact structured rating counts only; no abbreviated votes. Credit ordering is local captured role order, and `actor` is used as the notebook's combined cast code without gender inference. The web subset will not necessarily match IMDb's official principal credits or historical coverage.

## Notebook

Open `notebooks/IMDb_Rating_Jina_TabM_web.ipynb`. Set `TV1_EXPORT_DIR` in an initial cell (or in your runtime environment):

```python
import os
os.environ['TV1_EXPORT_DIR'] = '/absolute/path/to/data/export/imdb_web_notebook'
```

Run through the data integrity audit. The next cell deliberately stops by default. Only set `TV1_ENABLE_TRAINING=1` for a sufficiently large cohort spanning training, validation and test years. The original notebook expects enough records for EDA, nonmissing medians and GPU training; the new gate checks minimum split counts but does not guarantee these conditions. Existing model cells are retained; all old outputs cleared. Artifacts are isolated by source-manifest hash. Recompute all results for any new source. Do not reuse metrics from the original IMDb archive run.

## Tests / status

```powershell
$env:PYTHONPATH = 'src'
python -m pytest -q integration_checks --confcutdir=integration_checks
```

Offline tests use artificial fixtures only (never actual acquisition evidence). The five tests check parser identity, birth year/profession parsing, schema and hashes, unknown/missing values, source rejection, latest-record selection. The original source repo's full suite and live browsing have not been run in this environment; DuckDB, Selenium and PyArrow are unavailable and package installation failed. Notebook code syntax was checked, but actual DuckDB scan, GPU training, and integration on real website pages require local verification. No web output files or fake logs are shipped.

## Exact changed/new files for review

- `src/movierating/ingestion/crawl_imdb_person.py` (new)
- `src/movierating/ingestion/imdb_notebook_export.py` (new)
- `notebooks/IMDb_Rating_Jina_TabM_web.ipynb` (new copy; original unchanged)
- `integration_checks/test_web_notebook_export.py` (new)
- `docs/TV1_NOTEBOOK_INTEGRATION.md` (this file)
- `README.md` (link to this guide)

After local execution, share the export manifest and preparation audit output, plus actual error logs if any. Do not share the full dataset unless needed and permitted.
