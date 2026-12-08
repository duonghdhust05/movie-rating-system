# ADR-0001: Multi-Source Ingestion (Bronze), Entity Resolution & Survivorship Policy

**Date**: 2026-12-05
**Status**: accepted
**Deciders**: TV1 (Data Engineering), TV2 (Data Preparation & Features), synced with TV3–TV5

## Context

After TV1's initial SOLID refactor (`e34ed1b`), `EnrichmentPipeline` and `MovieRepository` introduced clean `Protocol`-based abstractions, but the underlying storage contract and TV2's data preparation remained hardwired to a fixed 2-source assumption (`IMDb + Wiki`):
- All external sources overwrite a single table `wiki_revisions(tconst PRIMARY KEY)` via `WikiMovieRecord`, blocking sources without IMDb `tconst` or with new fields.
- Merging non-`as-of` fallback sources (e.g., TMDB) directly inside `merge_wiki_records()` keeps `data_source="wikidata_wikipedia"` with zero field-level provenance, risking silent temporal leakage.
- Batch checkpointing skips any `tconst` present in `wiki_revisions`, preventing incremental backfill when a new source is added.
- `BatchMovieSource` and `enrich_one()` lack per-source HTTP fault isolation, and TV2's `matching.py` only resolves `movies_df <-> wiki_df`.

## Decision

We adopt a **Bronze / Silver / Gold Medallion + Pragmatic Pythonic SOLID (`Protocol` + Registry)** contract across TV1 and TV2 while keeping 100% backward compatibility for TV3–TV5:

1. **Bronze Multi-Source Storage (TV1):** Add `source_enrichment_raw` table with composite key `(source_name, source_record_id, as_of_date)`, nullable `tconst_hint`, `supports_as_of BOOLEAN`, `payload_json`, and `fetched_at`. Retain `wiki_revisions` as the backward-compatible reconciled projection so existing TV2/TV5 queries never break.
2. **Temporal Safety, Provenance & Fault Isolation (TV1):**
   - Every `SingleMovieSource` / `BatchMovieSource` declares `supports_as_of: bool` (default `False` fail-closed for non-historical sources like TMDB).
   - `WikiMovieRecord` carries `field_provenance: dict[str, str]` and updates `data_source` whenever a secondary/fallback source fills fields (never disguising non-`as-of` fields as `wikidata_wikipedia`).
   - Per-source checkpointing (`list_pending_movies(..., source_name=...)`) allows backfilling newly added sources on existing movies.
   - `EnrichmentPipeline` isolates `httpx.HTTPError` per source in both `enrich_batch()` and `enrich_one()`, reporting `errors_by_source` and `coverage_by_source`.
   - `SourceRegistry` enables config-driven source registration without editing orchestrator logic.
3. **Generic Multi-Source Matching & Survivorship (TV2):**
   - Generalize `matching.py` with `SourceMatchSpec` + `match_external_source()` (keeping `match_imdb_and_wiki()` as a thin wrapper) and add `reconcile_sources()` applying explicit config-driven field priority (`FIELD_SURVIVORSHIP_PRIORITY`) while preserving `field_provenance`.
   - Add `FeatureBlock` (`Protocol`) support in `FeatureTransformer` so new source-derived feature groups can plug into `fit()` / `transform()` without rewriting core transformer code.
4. **4-Axis Refactor Eval Gate:** Every multi-source refactor is evaluated Before vs. After via `scripts/eval_refactor_scorecard.py` on Extensibility/Complexity (`C901`), Data Quality & Parity (`max |ΔX|`), Latency, and Fault Isolation + 3-Tier Pipeline Gate (`tests/unit`, `tests/contracts`, `tests/ml_invariants`).

## Alternatives Considered

### Alternative 1: Keep Single `wiki_revisions` Table and Add Nullable Columns per New Source

- **Pros**: Zero new tables; minimal migration effort in Wave 1.
- **Cons**: Schema explodes with every new source; overwrites destroy raw provenance; cannot store records lacking `tconst`; batch resume cannot backfill a new source for previously crawled movies.
- **Why not**: Violates Open/Closed Principle at the data layer and creates silent temporal leakage when non-`as-of` fallbacks overwrite or blend into `wikidata_wikipedia`.

### Alternative 2: Full Enterprise Event-Driven Ingestion + Separate Feature Store (Feast / Airflow)

- **Pros**: Industry-standard at large company scale.
- **Cons**: Excessive operational overhead, steep setup cost, and high over-engineering risk for a 5-member course project running locally on DuckDB + FastAPI.
- **Why not**: Fails the pragmatic course-project constraint; DuckDB Bronze tables + Python `Protocol` registries achieve the same decoupling with `< 15%` abstraction overhead.

## Consequences

### Positive

- Adding Source #4 (e.g., OMDb, Box Office Mojo, Rotten Tomatoes) requires only 1 new connector implementing `SingleMovieSource`/`BatchMovieSource` + 1 registry entry (Blast Radius `<= 1` config file).
- Zero silent leakage: TV2 and TV4 can audit `field_provenance` and `supports_as_of` per field and run source-level ablation studies.
- 100% backward compatible with `movies_raw`, `wiki_revisions`, `feature_table.parquet`, and `FeatureTransformer.fit_transform_batch()`.

### Negative

- Slightly higher DuckDB storage footprint from storing raw per-source records in `source_enrichment_raw` alongside the reconciled `wiki_revisions` projection.
- Two-step reconciliation (`match_external_source` -> `reconcile_sources`) adds minor overhead when > 1 external source is active.

### Risks

- **Risk**: Non-`as-of` sources (`supports_as_of=False`) accidentally leaking future metadata into training splits.
  - **Mitigation**: `reconcile_sources(..., require_as_of=True)` filters out `supports_as_of=False` rows by default during training unless explicitly enabled for controlled ablation; locked by Tier 3 `tests/ml_invariants/test_anti_leakage.py`.
