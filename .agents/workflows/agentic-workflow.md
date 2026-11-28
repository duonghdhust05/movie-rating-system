---
description: Quy trình Kỹ nghệ Agent Có Giám sát cho Python ML (Human-in-the-Loop Agentic Engineering Workflow - 7 Giai đoạn & 5 Gates)
argument-hint: "[tên tính năng | WBS | mô tả yêu cầu]"
---

# Quy trình Kỹ nghệ Agent Có Giám sát (Agentic Engineering Workflow — Python ML)

> **Authority:** [AGENTS.md](../../AGENTS.md) & [`.agents/skills/`](../skills/)
> **Mô hình phối hợp:** Developer là Người gác cổng (Architect & Gatekeeper); AI là Động cơ thi công chính xác cao.

Chu trình 7 bước khép kín: `Plan -> Test -> Implement -> Review -> Verify -> Remember -> Improve`.

---

## 5 NGUYÊN TẮC CHỈ ĐẠO (NORTH STAR)

1. **Agent-First:** Thu hẹp phạm vi vào seam kỹ thuật hẹp (<= 4 files). Không đọc `outputs/`, `.venv/`, `data/raw/`.
2. **Test-Driven (Anti-Illusion TDD):** Với tác vụ T2, test phải FAIL ĐỎ trước khi viết code sản xuất.
3. **Security-First & Fail-Closed:** Validate I/O qua `contracts/` & `docs/upstream-contracts/`. Cấm `fillna(0)` cho tiền/xác suất, cấm `except: pass` và cấm rò rỉ IP/PII (`audit_leakage.py`).
4. **Pure Upstream SSOT & Thin Notebooks:** Không nhân bản luật Tầng 1 sang Python; logic ML nằm trong `src/odl/`, `notebooks/` chỉ là driver mỏng được `nbstripout` làm sạch.
5. **Plan Before Execute:** Luôn lập Micro-Plan (<= 60 dòng) theo `plan-drift` và dừng chờ Dev duyệt tại Gate 1.

---

## 7 BƯỚC THỰC HIỆN & CÁC CỔNG KIỂM SOÁT

### 1. Giai đoạn 1: PLAN (`.agents/skills/plan-drift/SKILL.md`)

- Kiểm tra `git status -sb`, `git rev-parse --short HEAD`, `python scripts/verify_upstream_contracts.py`, và quét `git grep`.
- Xuất bản Micro-Plan (<= 60 dòng) kèm Verification Plan (`pack-ml-eval.md` cho T2).
- **GATE 1 (DEV PLAN APPROVAL):** DỪNG LẠI chờ Dev duyệt trước khi sửa file.

### 2. Giai đoạn 2: TEST — RED Gate cho T2 (`.agents/skills/adversarial-tdd/SKILL.md`)

- Nạp `.agents/skills/adversarial-tdd/packs/pack-ml-eval.md`.
- Viết Living Spec Probes (`[AC-XX][ProbeType]`) và chạy `pytest -v <test-file>` chứng minh FAIL ĐỎ đúng assertion.
- **GATE 2 (DEV RED TEST VERIFICATION):** Xuất bảng `AC -> Test -> RED` và DỪNG LẠI chờ Dev duyệt.

### 3. Giai đoạn 3: IMPLEMENT (Minimum Green & Pure `src/odl/`)

- Hiện thực mã tối thiểu trong `src/odl/` với type annotations đầy đủ cho `mypy`, giữ notebooks mỏng.
- Tuyệt đối không làm yếu test đã duyệt ở Gate 2.

### 4. Giai đoạn 4: REVIEW (`.agents/skills/preflight-audit/SKILL.md`)

- Chạy `bash scripts/agent-preflight.sh` (hoặc `--scoped <files...>` khi chạy song song).
- Soi Diff: Scope creep, Test Immutability, Anti-Illusion, Fail-Closed, Clean-Room & Contract conformance.
- **GATE 3 (DEV CODE AUDIT APPROVAL):** Trình handoff và DỪNG LẠI chờ Dev duyệt.

### 5. Giai đoạn 5: VERIFY (Quality Gates & Gate 4 Evidence)

- Chạy bộ chuẩn:
  - `ruff check .` & `ruff format --check .` (`0` errors)
  - `mypy src/odl scripts` (`0` errors)
  - `pytest -v` (với `pytest-randomly`, `100%` PASS)
  - `python scripts/validate_dataset.py`
  - `python scripts/audit_leakage.py` (`0` violations)
  - `python scripts/verify_upstream_contracts.py` (`100%` PASS)
- **GATE 4 (DEV VERIFICATION ACCEPTANCE):** Nghiệm thu hoàn tất trước khi merge PR.

### 6. Giai đoạn 6: REMEMBER (`.agents/skills/session-checkout/SKILL.md`)

- Chạy `/checkout` cuối phiên để cập nhật `.scratch/checkpoints/<branch-slug>.md` và xuất Daily Report 4 trường.

### 7. Giai đoạn 7: IMPROVE (Gate 5)

- Chỉ kích hoạt 5-Whys RCA khi lọt lỗi hoặc cùng 1 lớp lỗi bị trả về Gate 3 >= 2 lần.
- Thứ tự ưu tiên khóa lỗi: **`ruff`/`mypy`/`agent-preflight.sh`/CI > Skill update > `AGENTS.md` (giữ <= 120 dòng)**.
