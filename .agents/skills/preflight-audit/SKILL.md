---
name: preflight-audit
description: >
  Run deterministic mechanical Pipeline Gate checks (ruff check, ruff format,
  3-tier pytest: unit, contracts, ml_invariants/smoke) plus an invariant & refactor
  diff audit before Gate 3 review on T1/T2 tasks in movie-rating-system.
---

# Skill: Mechanical Pipeline Gate & Diff Audit (Stage 5 — Gate 3)

## 1. Run Deterministic Pipeline Gate First (No Self-Grading)

- **Gate 1 — Lint & Format (matches `.github/workflows/ci.yml`):**
  ```bash
  uv run ruff check .
  uv run ruff format --check .
  ```
- **Gate 2 — Fast Unit & Data Contract Suites:**
  ```bash
  uv run pytest tests/unit/ tests/contracts/ -v
  ```
- **Gate 3 — ML Invariants & Behavioral Eval Smoke Suite:**
  ```bash
  uv run pytest tests/ml_invariants/ -v
  ```
  If any check fails, fix it before submitting. Never report PASS without observed output.

## 2. Scoped Diff Inspection (Human-Value & Refactor Checks)

1. **Scope Creep:** Compare `git diff --stat` against Gate 1 impacted files. Revert unapproved edits.
2. **Test Immutability Audit (T2):** Verify no Gate-2 approved assertions in `tests/` were weakened or skipped (`xfail(strict=True)` only for unimplemented future waves).
3. **Anti-Illusion Test Check:** Confirm zero mocks of internal pandas/polars/duckdb APIs or formulas, zero bare `assert True`, and hardcoded hand-computed expected values.
4. **Fail-Closed Data & Contract Check:** Audit `fillna(...)`, `except`, and fallback paths — zero silent error swallowing, zero `Inf/-Inf`, and zero fake zero budgets/runtimes/ratings.
5. **Anti-Leakage & Value-Parity Skew:** Confirm zero `FORBIDDEN_LEAKAGE_COLUMNS` in `X`, strict `as-of t₀` boundaries, and `FeatureTransformer` batch-vs-single **schema + numerical value parity**.
6. **REFACTOR & Behavioral Eval Check (T2):** Confirm hot Python row loops were reviewed for vectorization, `fit()`/`transform()` state boundaries are clean, and downstream mini-batch overfit smoke check passes with finite gradients/predictions.

## 3. Handoff Package for Dev (Gate 3)

Present concisely:

- **Pipeline Gate Summary:** exit status of `ruff check`, `ruff format --check`, 3-tier `pytest -v` counts (`unit` / `contracts` / `ml_invariants`), and `git diff --stat`.
- **AC Traceability Block:** compact `pytest -v` output showing `[AC-XX][Probe]` tests passing GREEN.
- **Refactor & Behavioral Eval Summary:** vectorization / `fit`-`transform` notes and mini-batch overfit smoke check metrics.
- **Deviations / Test Diff Disclosure:** any plan deviation or post-Gate-2 test edit (1-line justification each).
- **Gate 4 Evidence Checklist (T2 only):** relevant items from `.agents/skills/adversarial-tdd/packs/pack-ml-eval.md`.

**STOP** and wait for Dev Gate 3 approval. Max 1 differential fix round if rejected.
