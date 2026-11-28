---
name: adversarial-tdd
description: >
  Design and write failing (RED), human-readable, anti-illusion adversarial tests
  before implementing high-risk ML tasks in movie-rating-system (temporal splits,
  as-of t0 ingestion & cast/crew history, anti-leakage features, MAPIE conformal
  intervals, SHAP additivity, MLflow model gate, and Pydantic/API contracts).
  Use ONLY after Gate 1 approval on T2 tasks.
---

# Skill: Adversarial TDD & Living Spec (Stage 2 — RED Gate)

## 1. Load Layer Pack (Lazy Disclosure)

Read the ML evaluation probe pack before designing tests:

- `packs/pack-ml-eval.md`

## 2. Mandatory Core Probes (Map 1-to-1 to ACs)

1. **Temporal Split & Boundary Isolation:** Zero `tconst` overlap across `train` (`<=2023`), `val` (`2024`), `test` (`2025`), and `prospective` (`>=2026`); Optuna, PCA, and Conformal calibration strictly exclude `Test 2025`.
2. **Anti-Leakage, `as-of t₀` & Contracts:** Zero `FORBIDDEN_LEAKAGE_COLUMNS` in `X` (metadata like `eval_num_votes` kept outside `X`); MediaWiki requests pass `rvdir=older` and `rvstart=<as_of_date>T23:59:59Z` (`t₀ = 0` or `T-7`); Pydantic (`WikiMovieRecord`, `PredictRequest`, `PredictResponse`) and `FeatureTransformer` batch-vs-single parity pass strictly.
3. **Causal Cast/Crew History & Entity Matching:** Mutating future films of the same `nconst` causes zero numerical change to past `director_prev_*` / `cast_top3_prev_*` features; `MIN_NUM_VOTES = 100` excludes noisy films; Tier 1 exact `tconst` (`P345`) overrides Tier 2 fuzzy matching.
4. **Fail-Closed, Conformal Prediction & XAI Integrity:** Invalid payloads/IDs fail explicitly (`ValidationError`, `422`, `404`, no silent `fillna(0)`); `MAPIE` calibrates on `Val 2024` with `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; `SHAP` `TreeExplainer` satisfies `expected_value + sum(shap_values) ≈ predict(row)`; Model Gate promotes to `Production` only when `val_mae` beats baseline by `>= 5%`.
5. **Metrics, Slicing, Drift & Reproducibility:** Hand-computed fixtures match `compute_regression_metrics()` and `evaluate_by_slices()` (including vote tiers `100–999` vs `>= 1000`); `evaluate_prospective_predictions()` joins frozen `predictions` with `rating_snapshots`; `compute_feature_drift()` flags shifts; identical seeds and `joblib` save/load yield reproducible outputs.

## 3. Six Hard Anti-Illusion Rules (Zero Fake Tests)

1. **Mock Only at the Edge:** Mock ONLY external boundaries (Wikimedia/Wikidata/TMDB HTTP via `httpx.MockTransport`, external MLflow servers, model downloads). NEVER mock internal Pydantic validators (`movierating.schemas`), `FORBIDDEN_LEAKAGE_COLUMNS` checks, splitters, or metric formulas.
2. **State Verification over Call Count:** Assert concrete returned ratings, intervals, SHAP factors, DataFrames, metrics, or raised `ValueError`/`ValidationError`/`MovieNotFoundError`.
3. **Ban Weak Assertions:** Never use `assert x is not None` or `assert True` as primary assertions. Always pass `match=` to `pytest.raises(...)` when asserting custom error messages.
4. **Hardcode Independent Expected Values:** Never recompute expected answers with the production formula inside the test. Use hand-calculated values and `pytest.approx(...)` / `np.isclose(...)`.
5. **Order Independence:** Every test uses isolated fixtures (`tmp_path`, local `np.random.default_rng`) with zero shared DB or global state mutation.
6. **Test Immutability Lock (Post-Gate 2):** Once Dev approves RED tests at Gate 2, NEVER weaken assertions, delete cases, or add `@pytest.mark.skip` during Stage 3.

## 4. Human-Readable Living Spec Standard

1. **Traceable Test Names:** Prefix test docstrings/names or `@pytest.mark.parametrize` IDs with `[AC-XX][ProbeType]` (e.g., `def test_ac01_probe_split_zero_tconst_overlap():`).
2. **Truth Tables (`@pytest.mark.parametrize`):** Consolidate edge-case permutations (e.g., budget currencies, `t₀ = 0` vs `T-7`, vote thresholds) into clean parametrized tables.
3. **Arrange / Act / Assert:** Keep each test <= 25 lines with explicit input builders.

## 5. Mechanical Verification (RED Proof — Gate 2)

1. Run: `uv run pytest -v <test-file>`
2. Confirm tests **FAIL on the expected business/math assertion or `NotImplementedError`** (NOT syntax, import, or fixture errors).
3. Present a compact **AC -> Test -> RED Table** before the raw failure output, then **STOP** for Dev Gate 2 approval.
