---
name: preflight-audit
description: >
  Run deterministic mechanical pre-flight checks (diff hygiene, ruff check,
  ruff format, pytest, and contract/anti-leakage suites) plus an invariant-focused
  diff audit before Gate 3 review on T1/T2 tasks in movie-rating-system.
---

# Skill: Mechanical Pre-Flight & Diff Audit (Stage 4 — Gate 3)

## 1. Run Deterministic Checks First (No Self-Grading)

- **Repo-wide lint & format (matches `.github/workflows/ci.yml`):**
  ```bash
  uv run ruff check .
  uv run ruff format --check .
  ```
- **Scoped lint & format (when working in parallel on owned files):**
  ```bash
  uv run ruff check <owned-files...>
  uv run ruff format --check <owned-files...>
  ```
- **Verbose Living Spec & Contract Tests:**
  ```bash
  uv run pytest -v tests/test_contracts.py <touched-test-files...>
  ```
  If any check fails, fix it before submitting. Never report PASS without observed output.

## 2. Scoped Diff Inspection (Human-Value Checks Only)

1. **Scope Creep:** Compare `git diff --stat` against Gate 1 impacted files. Revert unapproved edits.
2. **Test Immutability Audit (T2):** Verify no approved `tests/test_*.py` assertions were weakened after Gate 2.
3. **Anti-Illusion Test Check:** Confirm zero mocks of internal schemas/formulas/contracts, zero bare `assert True`, and hardcoded hand-computed expected values.
4. **Fail-Closed Data:** Audit `fillna(...)`, `except`, and fallback paths — zero silent error swallowing or fake zero budgets/runtimes/ratings.
5. **Anti-Leakage & Contracts:** Confirm zero `FORBIDDEN_LEAKAGE_COLUMNS` in `X`, strict `as-of t₀` boundaries, `FeatureTransformer` batch-vs-single parity, and `tests/test_contracts.py` passing.

## 3. Handoff Package for Dev (Gate 3)

Present concisely:

- **Preflight Summary:** exit status of `ruff check`, `ruff format --check`, `pytest -v` counts, and `git diff --stat`.
- **AC Traceability Block:** compact `pytest -v` output showing `[AC-XX][Probe]` tests passing GREEN.
- **Deviations / Test Diff Disclosure:** any plan deviation or post-Gate-2 test edit (1-line justification each).
- **Gate 4 Evidence Checklist (T2 only):** relevant items from `.agents/skills/adversarial-tdd/packs/pack-ml-eval.md`.

**STOP** and wait for Dev Gate 3 approval. Max 1 differential fix round if rejected.
