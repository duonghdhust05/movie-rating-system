# Layer Pack: Pipeline Gate & Behavioral Eval Probes (`pack-ml-eval`)

Use this checklist when designing `[AC-XX][Probe]` RED tests, executing REFACTOR Behavioral Eval, and verifying Gate 4 Evidence for high-risk ML & data tasks in `movie-rating-system`.

## 1. Tier 2 — Data Contract & Schema Probes (`tests/contracts/`)

- [ ] **Exact Column & Dtype Lock:** Assert `feature_table.parquet` and `X` match exact ordered column names and strict dtypes (`float64` for continuous/embeddings, `int64` for counts/binary flags, `string`/`object` only in metadata).
- [ ] **Domain Ranges & Zero `Inf`:** Assert `budget_usd > 0` (when non-null), `log_budget_usd >= 0`, `30 <= runtime_minutes <= 360`, `1 <= release_month <= 12`, binary indicators (`is_*`, `genre_*`, `country_*`) strictly in `{0, 1}`, `1.0 <= target_rating <= 10.0`, and **zero `Inf / -Inf`** across every numeric column.
- [ ] **Max Null Rate Budget:** Assert `0.0%` null on non-nullable columns (`tconst`, `release_year`, `split`, `target_rating`, `eval_num_votes`, `is_*`, `genre_*`, `country_*`, `num_production_companies`, `director_prev_movies_count`, `cast_top3_prev_movies_sum`, `plot_char_len`, `plot_emb_*`), and bounded null rates on optional features (`budget_usd`, `runtime_minutes`, `*_prev_avg_rating`).
- [ ] **Forbidden Column Blocklist (`FORBIDDEN_LEAKAGE_COLUMNS`):** Assert `assert_no_forbidden_columns(X)` rejects all 10 forbidden columns + `eval_num_votes` case-insensitively.
- [ ] **Pydantic, DB & API Contracts:** Validate `WikiMovieRecord`, `PredictRequest`, `PredictResponse`, 6 DuckDB contract tables, and HTTP `200`/`404`/`422` boundaries.

## 2. Tier 3.1 — Temporal Split & Anti-Leakage Probes (`tests/ml_invariants/test_anti_leakage.py`)

- [ ] **Zero Entity Overlap (`tconst`):** Pairwise disjoint `tconst` sets across `train` (`<=2023`), `val` (`2024`), `test` (`2025`), and `prospective` (`>=2026`).
- [ ] **Test 2025 Lockout:** Optuna (`tune.py`), PCA (`text_features.py`), and Conformal calibration (`conformal.py`) strictly exclude `Test (2025)`.
- [ ] **Future-Permutation & Same-Year Invariance:** Mutating ratings/votes of films with `date/year >= target as_of_date` causes zero numerical change to `director_prev_*` / `cast_top3_prev_*`.
- [ ] **MediaWiki `as-of t₀` Compliance:** `fetch_wiki_revision_asof()` sends `rvdir=older` and `rvstart=<as_of_date>T23:59:59Z` (`t₀ = 0` and `T-7`).

## 3. Tier 3.2 — Train-Serving Skew Probes (`tests/ml_invariants/test_train_serving_skew.py`)

- [ ] **Schema + Numerical Value Parity:** Assert `FeatureTransformer.transform_single_movie()` matches the corresponding row of `fit_transform_batch()` on **column names, order, dtypes, AND exact numerical values** (`assert_frame_equal` / `np.allclose`), with zero skew.
- [ ] **Cold-Start Artifact Persistence:** Fresh `FeatureTransformer` loaded solely from saved `pca_model.joblib` + `people_history_latest.parquet` matches live fitted instance bit-for-bit.

## 4. Tier 3.3 — Dirty & Edge Data Resilience Probes (`tests/ml_invariants/test_dirty_edge_resilience.py`)

- [ ] **Empty & Degenerate Cohorts:** Empty DataFrames, all-filtered cohorts, or single-row batches fail cleanly with typed `ValueError` or return valid empty contract frames (zero uncaught `KeyError`/`IndexError`).
- [ ] **All-Null & Extreme Outliers:** Cohort with 100% missing `budget`/`plot_summary`/`countries`/`credits`, negative/huge `runtime` (`-50`, `99999`), malformed JSON, Unicode/HTML noise, and duplicate `tconst` never produce `Inf` or silent `fillna(0)`.
- [ ] **Unseen Inference Categories:** Unknown genres, unseen countries (`-> country_Other`), unknown currencies (fail-closed `-> None`), and brand-new `nconst` (`-> debut flag = 1, avg = NaN`) transform cleanly at serving time.

## 5. Tier 3.4 — Determinism & Idempotency Probes (`tests/ml_invariants/test_determinism_idempotency.py`)

- [ ] **Repeatability & Row-Order Invariance:** Running `fit_transform_batch()` twice or permuting DB input row order produces bit-identical `feature_table.parquet` (sorted by `tconst`).
- [ ] **Idempotent Writes & Reproducible Training:** Re-running `ingest_imdb_to_db`, `run_full_batch_crawl` resume, and `fit_transform_batch` produces zero duplicate rows; fixed seeds + `joblib` save/load yield identical predictions.

## 6. Tier 3.5 — REFACTOR Smoke Check & Behavioral Eval (`tests/ml_invariants/test_behavioral_smoke.py`)

- [ ] **Downstream Tiny-Batch Overfit Smoke Check:** Feed `FeatureTransformer` output (`n = 32..64` synthetic signal cohort) into `LGBMRegressor` and a gradient/linear model (`Ridge` after imputation/scaling); verify `train_mae` drops sharply below mean baseline (`< 0.25`) with **zero `NaN`/`Inf` predictions or gradients**.
- [ ] **Feature Signal & Directional Sanity:** Non-trivial signal features are not zero-variance; directional perturbation on synthetic signal moves predictions in the expected direction within `[1.0, 10.0]`.
- [ ] **Conformal Prediction & SHAP Integrity (`TV4`):** `MAPIE` calibrated on `Val 2024` satisfies `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; `SHAP` `TreeExplainer` satisfies `expected_value + sum(all_shap_values) ≈ predict(row)`.
- [ ] **Model Gate, Slicing & Drift (`TV4`):** `should_promote_model()` promotes only when `val_mae` beats baseline by `>= 5%`; slice metrics (`100–999` vs `>= 1000` votes) and `compute_feature_drift()` match hand-calculated fixtures.
- [ ] **Vectorization & `fit`/`transform` Hygiene:** No hot Python row loops on large tables without benchmark justification; `fit()` state is isolated from pure `transform()` calls.
