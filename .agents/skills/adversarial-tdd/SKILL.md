---
name: adversarial-tdd
description: >
  Design and execute the 3-tier Pipeline Gate + Behavioral Eval TDD workflow
  (RED -> GREEN -> REFACTOR) for high-risk ML & data tasks in movie-rating-system:
  Unit tests, Data Contracts, ML Invariants (Anti-Leakage, Train-Serving Skew,
  Dirty Data Resilience, Determinism/Idempotency), and Downstream Behavioral Smoke Checks.
  Use ONLY after Gate 1 approval on T2 tasks.
---

# Skill: Pipeline Gate + Behavioral Eval TDD (RED -> GREEN -> REFACTOR)

## 1. Load Layer Pack (Lazy Disclosure)

Read the ML evaluation & behavioral probe pack before designing tests:

- `packs/pack-ml-eval.md`

## 2. Three-Tier Test Architecture (Mandatory Mapping)

Every T2 feature/pipeline change MUST place tests into the matching risk tier:

1. **Tier 1 — Unit Tests (`tests/unit/`):**
   - Pure feature formulas, datetime/string/currency parsers, categorical mappings, missing-value semantics, metric/gate math, and HTTP boundary connectors (`httpx.MockTransport`).
   - **Trim Bloat:** NEVER mock internal `pandas`/`polars`/`duckdb` DataFrame APIs without asserting real output data.
2. **Tier 2 — Data Contract & Schema Tests (`tests/contracts/`):**
   - Lock exact column names & ordering, `dtype` per column, valid value domains (e.g., `budget_usd > 0`, `runtime_minutes in [30, 360]`, `release_month in [1, 12]`, binary flags in `{0, 1}`, ratings in `[1.0, 10.0]`), **max allowed null rates** (`0%` for non-nullable cols), **zero `Inf / -Inf`** after transformation, `FORBIDDEN_LEAKAGE_COLUMNS` blocklist, plus Pydantic/DB/API contracts.
3. **Tier 3 — ML-Specific Pipeline Invariants & Behavioral Eval (`tests/ml_invariants/`):**
   - **Anti-Leakage:** Zero `tconst` overlap across temporal splits (`<=2023`, `2024`, `2025`, `>=2026`); future-permutation & same-year invariance for cast/crew history; `Test 2025` lockout for PCA/Optuna/Conformal; MediaWiki `rvdir=older` & `rvstart=<as_of_date>T23:59:59Z`.
   - **Train-Serving Skew:** `FeatureTransformer.transform_single_movie()` matches `fit_transform_batch()` on **BOTH schema/dtypes AND exact numerical values** (`np.allclose` / `assert_frame_equal`), plus cold-start artifact reload parity.
   - **Dirty & Edge Data Resilience:** Empty DataFrames, single-row inputs, all-null optional columns, extreme outliers (`runtime=-50/99999`, huge budgets), malformed JSON/Unicode/HTML strings, duplicate `tconst`, unseen genres/countries/currencies/`nconst` at inference — fail-closed or gracefully preserve `NaN` (zero silent `fillna(0)`).
   - **Determinism & Idempotency:** Repeated runs and row-order permutations produce identical outputs (`assert_frame_equal`), repeated DB/artifact writes remain idempotent, pinned seeds yield identical training/sampling results.
   - **Behavioral Eval & Downstream Smoke Checks (`@pytest.mark.smoke`):** Feed real `FeatureTransformer` outputs into downstream models (`LGBMRegressor` + linear/gradient sanity) to verify tiny-batch overfitting (`n = 32..64`), zero `NaN`/`Inf` gradients/predictions, non-constant signal features, SHAP local additivity, and Conformal interval bounds.

## 3. Six Hard Anti-Illusion Rules (Zero Fake Tests)

1. **Mock Only at the Edge:** Mock ONLY external boundaries (Wikimedia/Wikidata/TMDB HTTP via `httpx.MockTransport`, external MLflow servers, HuggingFace encoder downloads). NEVER mock internal Pydantic validators, `FORBIDDEN_LEAKAGE_COLUMNS` checks, pandas/polars internals, splitters, or metric formulas.
2. **State Verification over Call Count:** Assert concrete returned DataFrames, numerical values, dtypes, intervals, SHAP factors, metrics, or typed exceptions.
3. **Ban Weak Assertions:** Never use `assert x is not None` or `assert True` as primary assertions. Always pass `match=` to `pytest.raises(...)` for custom errors.
4. **Hardcode Independent Expected Values:** Use hand-calculated expected answers with `pytest.approx(...)` / `np.isclose(...)`, never recompute using production formulas.
5. **Order Independence & No Silent Skips:** Isolated fixtures (`tmp_path`, in-memory DuckDB, local `np.random.default_rng`). Unimplemented future-wave tests MUST use `@pytest.mark.xfail(strict=True, raises=NotImplementedError, ...)` instead of plain `@pytest.mark.skip`.
6. **Test Immutability Lock (Post-Gate 2):** Once Dev approves RED tests at Gate 2, NEVER weaken assertions, delete cases, or add `@pytest.mark.skip` during GREEN or REFACTOR.

## 4. Three-Phase Execution Protocol (RED -> GREEN -> REFACTOR)

### Phase A — RED (Gate 2)
1. Prefix test names/docstrings or `@pytest.mark.parametrize` IDs with `[AC-XX][ProbeType]`, keep Arrange/Act/Assert <= 25 lines, consolidate edge cases in parametrized truth tables.
2. Run: `uv run pytest -v <new-test-files>`
3. Confirm tests **FAIL on the expected business/math/contract assertion or `NotImplementedError`** (NOT syntax/import/fixture errors).
4. Present a compact **AC -> Tier -> Test -> RED Table** before raw failure output, then **STOP** for Dev Gate 2 approval.

### Phase B — GREEN (Correctness First & Self-Verification)
1. Implement clean, explicit, readable code in `src/movierating/` prioritizing **logic correctness over premature optimization**.
2. Self-verify sequentially from fastest to deepest tier:
   ```bash
   uv run pytest tests/unit/ -v
   uv run pytest tests/contracts/ -v
   uv run pytest tests/ml_invariants/ -v
   ```
3. Confirm `git diff tests/` shows zero weakening of Gate 2 approved tests.

### Phase C — REFACTOR & Behavioral Eval (Mandatory before Gate 3)
1. **Vectorization Audit:** Replace hot Python loops (`iterrows`, `apply(axis=1)`, large `to_dict(orient="records")`) with vectorized `numpy`/`pandas`/`duckdb` ops where impactful; respect latency budgets (`transform_single_movie` < 200ms excl. HTTP).
2. **Sklearn-Style `fit` / `transform` Separation:** Separate state fitting (strictly on train) from pure side-effect-free transformation and disk/DB persistence.
3. **Downstream Smoke Check:** Run `@pytest.mark.smoke` verifying a downstream model can overfit a small batch (`n = 32..64`) from the feature pipeline with finite loss/gradients and real predictive signal.
4. **Behavioral Eval:** Verify zero-variance guards, directional/perturbation sanity, SHAP additivity, Conformal bounds, and serialization round-trip parity.
5. Re-run all 3 test tiers + `ruff check` + `ruff format --check` to prove zero regression before entering `preflight-audit`.
