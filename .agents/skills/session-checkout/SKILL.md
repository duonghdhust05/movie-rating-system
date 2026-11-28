---
name: session-checkout
description: >
  Synchronize branch-scoped session checkpoint (with negative memory) and generate
  a factual Daily Report from git history. Invoke explicitly via /checkout or when
  the user asks to wrap up / hand off a session. Do NOT auto-trigger mid-task.
---

# Skill: Session Checkout & Anti-Amnesia Ledger (Stage 6)

## 1. Gather Ground Truth from Git (Never Guess)

Run:

```bash
BRANCH=$(git branch --show-current | tr '/ ' '__')
SHA=$(git rev-parse --short HEAD)
git status --short
git log --since="midnight" --oneline
```

## 2. Update Branch-Scoped Checkpoint

Ensure `.scratch/` is gitignored, then write/update `.scratch/checkpoints/${BRANCH}.md`:

```markdown
# CHECKPOINT: <branch>

- **Verified HEAD:** `<SHA>` | **Updated:** `<YYYY-MM-DD HH:mm>`
- **Working Tree:** <clean | list modified files>
- **Last Verified Gates:** <exact commands run + observed pass counts; never fabricate>
- **Completed (with commits):**
  - `<sha>`: <deliverable>
- **Dead Ends / Rejected Approaches (DO NOT RETRY):**
  - <what was tried, why it failed, and constraint discovered>
- **Next Atomic Tasks:**
  1. <sharpest next step>
```

## 3. Output Factual Daily Report (Follow Team Format)

Generate strictly from observed git commits + verified test runs:

```markdown
- Ngày report: YYYY/MM/DD
- Đã hoàn thành:
  - [<sha>] <concrete deliverable + verified test counts>
- Kế hoạch ngày mai:
  - <atomic next task>
- Blocker? Khó khăn gì?:
  - <real blocker or "Không có">
```

## 4. Emit Verified Quick Resume Prompt

```text
RESUME: Run `git rev-parse --short HEAD && git status --short`, reconcile against `.scratch/checkpoints/<branch-slug>.md`, respect Dead Ends, and continue Next Atomic Tasks.
```
