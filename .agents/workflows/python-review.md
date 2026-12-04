---
description: Comprehensive Python ML code review for PEP 8 compliance, type safety, fail-closed hygiene, and anti-leakage using ruff and pytest.
---

# Python Code Review

Invokes the **python-reviewer** (and **mle-reviewer** when touching `src/movierating/` pipelines) for `movie-rating-system`.

## Workflow

1. **Identify Python Changes:** Inspect `git diff -- '*.py'` and `git status -sb`.
2. **Run Canonical Static & Test Checks:**
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest -v
   ```
3. **Security & Fail-Closed Audit:**
   - Zero bare `except: pass` or `except Exception: pass`
   - Zero `fillna(0)` for budgets/runtimes/ratings; zero `pickle.load(` or `yaml.load`
   - Zero `# type: ignore` or `# noqa` without explicit codes
   - Zero `FORBIDDEN_LEAKAGE_COLUMNS` (`num_votes`, `average_rating`, `target_rating`, `worldwide_gross`, `domestic_gross`, `awards`, `num_user_reviews`, `num_critic_reviews`) in feature matrix `X`
4. **Report Findings:** Order by CRITICAL / HIGH / MEDIUM with file:line references and PASS/BLOCK decision.
