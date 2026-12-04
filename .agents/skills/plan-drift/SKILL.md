---
name: plan-drift
description: >
  Pre-implementation reconnaissance, Spec-to-HEAD drift check, Call-Graph census,
  and concise Micro-Plan for T1/T2 tasks. Use when starting any T1 or T2 feature,
  bugfix, or refactor. Do NOT use for T0 trivial edits or pure brainstorming.
---

# Skill: Plan & Drift Check (Stage 1)

## 1. Mechanical Reconnaissance (Mandatory Before Planning)

1. **Verify workspace state:** Run `git status -sb` and `git rev-parse --short HEAD`.
2. **Contract & schema drift check:**
   - Run `uv run pytest tests/test_contracts.py -v` if touching schemas (`src/movierating/schemas.py`), config (`src/movierating/config.py`), or DB tables (`src/movierating/storage/db.py`).
   - Verify every referenced symbol, config key, schema, and file path against `HEAD` via `git grep` on `src/movierating/`, `ui/`, and `tests/`.
3. **Call-Graph census:** Run `git grep` on target function/class/config to list 100% of callers. Never guess callers.
4. **T2 Research Artifact (T2 only):** If scope spans > 1 module or has statistical/ML uncertainty, record verified facts + rejected approaches in `.scratch/research/<branch-slug>.md`.

## 2. Output Format: Micro-Plan (<= 60 lines)

Emit ONLY this compact structure (no essays, no full code blocks):

```markdown
### MICRO-PLAN [T1 | T2]: <Title>

- **HEAD Verified:** `<sha>` | **Drift findings:** <None or exact spec vs HEAD mismatches>
- **Call-Graph Callers:** <exact file list from grep>
- **Goals / Non-Goals:**
  - In scope: <1-3 bullets>
  - Explicitly out of scope: <1-2 bullets>
- **Impacted Files:** <target <= 4; if 5-8 for atomic caller parity, justify in 1 line>
- **Verification Plan:**
  - T1: <key uv run pytest / ruff check / ruff format assertions>
  - T2: <map 1-to-1 each AC to Adversarial Probes + pack: pack-ml-eval.md>
- **Open Risks / Rejected Approaches:** <if any>
```

## 3. Gate & Refinement Rules

- **STOP** after emitting the Micro-Plan and wait for Dev approval (`Gate 1`) before editing code or writing tests.
- On Dev feedback: apply **differential updates only** (do not rewrite approved sections).
- **Circuit Breaker:** Max 2 plan rounds. If ambiguity persists after round 2, stop and ask Dev for the exact contract or reference test.
