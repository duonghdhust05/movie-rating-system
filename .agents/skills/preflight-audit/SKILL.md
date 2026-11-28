---
name: preflight-audit
description: >
  Run deterministic mechanical pre-flight checks (diff hygiene, ruff, mypy,
  pytest-randomly, audit_leakage.py, verify_upstream_contracts.py) plus an
  invariant-focused diff audit before Gate 3 review on T1/T2 tasks.
---

# Skill: Mechanical Pre-Flight & Diff Audit (Stage 4 — Gate 3)

## 1. Run Deterministic Checks First (No Self-Grading)

- **Single agent / orchestrator:**
  ```bash
  bash scripts/agent-preflight.sh
  ```
- **Parallel sub-agent (shared worktree):**
  ```bash
  bash scripts/agent-preflight.sh --scoped <owned-files...>
  ```
- **Verbose Living Spec Output (touched test files):**
  ```bash
  pytest -v <touched-test-files...>
  ```
  If any check fails, fix it before submitting. Never report PASS without observed output.

## 2. Scoped Diff Inspection (Human-Value Checks Only)

1. **Scope Creep:** Compare `git diff --stat` against Gate 1 impacted files. Revert unapproved edits.
2. **Test Immutability Audit (T2):** Verify no approved `tests/test_*.py` assertions were weakened after Gate 2.
3. **Anti-Illusion Test Check:** Confirm zero mocks of internal formulas/contracts, zero bare `assert True`, and hardcoded hand-computed expected values.
4. **Fail-Closed Data:** Audit `fillna(...)`, `except`, and fallback paths — zero silent error swallowing or fake zero probabilities/amounts.
5. **Leakage, Contracts & Clean-Room:** Confirm `audit_leakage.py` and `verify_upstream_contracts.py` pass with 0 violations, `notebooks/` outputs are stripped, and `docs/upstream-contracts/` was not edited.

## 3. Handoff Package for Dev (Gate 3)

Present concisely:

- **Preflight Summary:** exit status, test counts (including `--randomly-seed` printed by `pytest-randomly`), and `git diff --stat`.
- **AC Traceability Block:** compact `pytest -v` output showing `[AC-XX][Probe]` tests passing GREEN.
- **Deviations / Test Diff Disclosure:** any plan deviation or post-Gate-2 test edit (1-line justification each).
- **Gate 4 Evidence Checklist (T2 only):** relevant items from `.agents/skills/adversarial-tdd/packs/pack-ml-eval.md`.

**STOP** and wait for Dev Gate 3 approval. Max 1 differential fix round if rejected.
