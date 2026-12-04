---
description: "Create a GitHub PR from current branch with unpushed commits — discovers templates, analyzes changes, pushes"
argument-hint: "[base-branch] (default: main)"
---

# Create Pull Request

**Input**: `$ARGUMENTS` — optional, may contain a base branch name and/or `--draft`.

## Phase 1 — VALIDATE

```bash
git branch --show-current
git status --short
git log origin/<base>..HEAD --oneline
```

- Must NOT be on `main` (create a feature branch such as `feat/tv2-data-prep-features`).
- Must pass `uv run ruff check .`, `uv run ruff format --check .`, and `uv run pytest -v` before pushing.

## Phase 2 — DISCOVER

1. Load `.github/pull_request_template.md`.
2. Analyze commits via `git log origin/<base>..HEAD --format="%h %s" --reverse` and `git diff origin/<base>..HEAD --stat`.

## Phase 3 — PUSH

```bash
git push -u origin HEAD
```

## Phase 4 — CREATE

Fill `.github/pull_request_template.md` sections honestly (only check boxes that were actually executed and observed passing) and run:

```bash
gh pr create --title "<PR title>" --base main --body "<PR body>"
```

## Phase 5 — VERIFY

```bash
gh pr view --json number,url,title,state,baseRefName,headRefName
gh pr checks 2>/dev/null || true
```

## Next Steps

- `/python-review` for final Python/ML diff review before merge.
