# Layer Pack: ML Evaluation, Anti-Leakage & Serving Probes (`pack-ml-eval`)

Use this checklist when designing `[AC-XX][Probe]` RED tests and verifying Gate 4 Evidence for high-risk ML & data tasks in `movie-rating-system`.

## 1. Temporal Split & Boundary Isolation Probes (`TV2`, `TV3`)

- [ ] **Zero Entity Overlap (`tconst`):** Assert `train`, `val`, `test`, and `prospective` splits have pairwise disjoint `tconst` sets (`set(a) & set(b) == set()`).
- [ ] **Strict Temporal Ordering:** Assert `max(train.release_year) <= 2023`, `val.release_year == 2024`, `test.release_year == 2025`, and `prospective.release_year >= 2026` (`assign_temporal_split`, `split_by_year`).
- [ ] **Test 2025 Lockout:** Assert Optuna hyperparameter tuning (`tune.py`), PCA fitting (`text_features.py`), and Conformal calibration (`conformal.py`) fit strictly on `Train (<= 2023)` / `Val (2024)` and never read `Test (2025)`.

## 2. Anti-Leakage, `as-of t₀` & Contract Probes (`TV1`, `TV2`, `TV5`)

- [ ] **Forbidden Column Blocklist (`FORBIDDEN_LEAKAGE_COLUMNS`):** Assert `assert_no_forbidden_columns(X)` rejects `num_votes`, `numVotes`, `average_rating`, `averageRating`, `target_rating`, `worldwide_gross`, `domestic_gross`, `awards`, `num_user_reviews`, and `num_critic_reviews` (any weighting/audit metadata such as `eval_num_votes` stays strictly outside `X`).
- [ ] **MediaWiki `as-of t₀` Revision Compliance:** Assert `fetch_wiki_revision_asof()` sends `rvdir=older` and `rvstart=<as_of_date>T23:59:59Z` (supporting both default `PREDICTION_OFFSET_DAYS = 0` and custom `T-7` for Wave 3 Prospective Eval); Wikidata/Wikipedia `as-of t₀` takes priority over optional `tmdb_fallback`.
- [ ] **Pydantic & API Contract Conformance:** Validate `WikiMovieRecord` (`tconst` starts with `tt`, `budget_amount >= 0`, `data_source`), `PredictRequest` (requires `imdb_id` or `title`, accepts optional `as_of_date`), and `PredictResponse` (`1.0 <= predicted_rating <= 10.0`, `lower <= predicted_rating <= upper`, non-empty `top_factors`).
- [ ] **Train–Inference Schema Parity:** Assert `FeatureTransformer.transform_single_movie()` produces exact column names, ordering, and dtypes matching `fit_transform_batch()` (`feature_table.parquet`) with zero train–inference skew.

## 3. Causal Cast/Crew History & Entity Matching Probes (`TV2`)

- [ ] **Future-Permutation Invariance (`as-of t₀`):** Take a multi-film timeline for a director or top-3 actor (`nconst`); mutate ratings/votes of films with `release_date/year >= target as_of_date` and assert `director_prev_avg_rating`, `director_prev_movies_count`, `cast_top3_prev_avg_rating`, and `cast_top3_prev_movies_sum` for the target film remain bit-identical (`==`).
- [ ] **Cohort & History Vote Threshold (`MIN_NUM_VOTES = 100`):** Assert films below `settings.MIN_NUM_VOTES` are excluded from training cohorts and cast/crew historical rating aggregates; debut directors/cast are explicitly marked (`prev_movies_count == 0`, debut flag) without leaking future films.
- [ ] **2-Tier Entity Resolution Isolation:** Assert Tier 1 exact `tconst` (`P345`) join strictly overrides Tier 2 fuzzy title matching (`rapidfuzz >= 92`, `release_year ± 1`), preventing cross-matches on same-title remakes (e.g., *Dune* 1984 vs 2021).

## 4. Fail-Closed, Conformal Prediction & XAI Integrity Probes (`TV4`, `TV5`)

- [ ] **Fail-Closed Boundaries:** Assert invalid `tconst`, negative budget, empty `/predict` payload (`422`), missing movie (`MovieNotFoundError` -> HTTP `404`), and `NaN`/`Inf` predictions fail explicitly with typed exceptions/status codes (no silent `fillna(0)` or raw `500` leaks).
- [ ] **Conformal Calibration & Bounds (`MAPIE`):** Assert `fit_conformal_regressor()` calibrates strictly on `Val 2024` (`alpha = 0.20` -> `80%` target coverage), and `predict_with_interval()` enforces `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`.
- [ ] **SHAP Local Additivity (`TreeExplainer`):** Assert `explain_single()` returns `top_k` items with exact keys `{"feature", "value", "shap_impact"}` ordered by `abs(shap_impact)` descending, and `expected_value + sum(all_shap_values) ≈ model.predict(row)`.
- [ ] **Model Gate & Registry Promotion:** Assert `should_promote_model()` / `promote_to_production()` grants `Production` alias only when `val_mae` beats `baseline_mae` by at least `min_improvement` (default `5%`).

## 5. Metrics, Slicing, Drift & Reproducibility Probes (`TV3`, `TV4`)

- [ ] **Hand-Computed Metric & Slice Equivalence:** Verify `mae`, `rmse`, `r2`, `within_0_5_pct`, and `within_1_0_pct` (`compute_regression_metrics`) plus slice evaluations (`genre`, `release_year`, `is_budget_missing`, and vote tiers `100–999` vs `>= 1000` in `evaluate_by_slices`) against hand-calculated toy fixtures.
- [ ] **Prospective Eval & Drift Detection:** Assert `evaluate_prospective_predictions()` joins frozen `predictions` (`t₀ = 0` & `T-7`) against latest `rating_snapshots` (`num_votes >= MIN_NUM_VOTES`), and `compute_feature_drift()` (`ks_2samp`) flags synthetic feature distribution shifts.
- [ ] **Reproducibility & Order Independence:** Run training/inference twice with the same seed and verify identical outputs; verify `joblib` save/load parity (`np.allclose`); verify all tests run cleanly in isolation (`tmp_path`, local `np.random.default_rng`).
