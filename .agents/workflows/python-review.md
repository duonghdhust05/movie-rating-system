---
description: Comprehensive Python ML code review for PEP 8 compliance, type safety, fail-closed hygiene, and anti-leakage using ruff, mypy, and pytest.
---

# Python Code Review

Invokes the **python-reviewer** (and **mle-reviewer** when touching `src/odl/` pipelines) for `opentrip-decision-lab`.

## Workflow

1. **Identify Python Changes:** Inspect `git diff -- '*.py'` and `git status -sb`.
2. **Run Canonical Static & Test Checks:**
   ```bash
   ruff check .
   ruff format --check .
   mypy src/odl scripts
   pytest -v
   python scripts/audit_leakage.py
   python scripts/verify_upstream_contracts.py
   ```
3. **Security & Fail-Closed Audit:**
   - Zero bare `except: pass` or `except Exception: pass`
   - Zero `fillna(0)` for amounts/probabilities; zero `pickle.load(` or `yaml.load`
   - Zero `# type: ignore` or `# noqa` without explicit codes
   - Zero `tier1.*`, `dedup.*`, `latent_*`, or raw `description` in `FEATURE_COLS`
4. **Report Findings:** Order by CRITICAL / HIGH / MEDIUM with file:line references and PASS/BLOCK decision.
