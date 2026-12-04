---
description: Quy trình Kỹ nghệ Agent Có Giám sát cho Python ML (Human-in-the-Loop Agentic Engineering Workflow - 7 Giai đoạn & 5 Gates)
argument-hint: "[tên tính năng | WBS | mô tả yêu cầu]"
---

# Quy trình Kỹ nghệ Agent Có Giám sát (Agentic Engineering Workflow — Python ML)

> **Authority:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](../../docs/playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md), [config.py](../../src/movierating/config.py), [schemas.py](../../src/movierating/schemas.py) & [`.agents/skills/`](../skills/)
> **Mô hình phối hợp:** Developer là Người gác cổng (Architect & Gatekeeper); AI là Động cơ thi công chính xác cao.

Chu trình 7 bước khép kín: `Plan -> Test -> Implement -> Review -> Verify -> Remember -> Improve`.

---

## 5 NGUYÊN TẮC CHỈ ĐẠO (NORTH STAR)

1. **Agent-First:** Thu hẹp phạm vi vào seam kỹ thuật hẹp (<= 4 files). Không đọc `.venv/`, `data/raw/`, `models/`, hoặc binary artifacts lớn.
2. **Test-Driven (Anti-Illusion TDD):** Với tác vụ T2, test phải FAIL ĐỎ trước khi viết code sản xuất.
3. **Security-First & Fail-Closed:** Validate I/O qua `src/movierating/schemas.py` & `src/movierating/config.py`. Cấm `fillna(0)` cho ngân sách/runtime/rating, cấm `except: pass` và cấm rò rỉ cột trong `FORBIDDEN_LEAKAGE_COLUMNS`.
4. **Pure `src/movierating/` & Zero Train-Inference Skew:** Toàn bộ logic dữ liệu, feature, modeling, evaluation nằm trong `src/movierating/`; batch train và API `POST /predict` dùng chung `FeatureTransformer` và tuân thủ `as-of t₀`.
5. **Plan Before Execute:** Luôn lập Micro-Plan (<= 60 dòng) theo `plan-drift` và dừng chờ Dev duyệt tại Gate 1.

---

## 7 BƯỚC THỰC HIỆN & CÁC CỔNG KIỂM SOÁT

### 1. Giai đoạn 1: PLAN (`.agents/skills/plan-drift/SKILL.md`)

- Kiểm tra `git status -sb`, `git rev-parse --short HEAD`, `uv run pytest tests/test_contracts.py -v` (khi chạm contract/schema), và quét `git grep` trên `src/movierating/`, `ui/`, `tests/`.
- Xuất bản Micro-Plan (<= 60 dòng) kèm Verification Plan (`pack-ml-eval.md` cho T2).
- **GATE 1 (DEV PLAN APPROVAL):** DỪNG LẠI chờ Dev duyệt trước khi sửa file.

### 2. Giai đoạn 2: TEST — RED Gate cho T2 (`.agents/skills/adversarial-tdd/SKILL.md`)

- Nạp `.agents/skills/adversarial-tdd/packs/pack-ml-eval.md`.
- Viết Living Spec Probes (`[AC-XX][ProbeType]`) và chạy `uv run pytest -v <test-file>` chứng minh FAIL ĐỎ đúng assertion.
- **GATE 2 (DEV RED TEST VERIFICATION):** Xuất bảng `AC -> Test -> RED` và DỪNG LẠI chờ Dev duyệt.

### 3. Giai đoạn 3: IMPLEMENT (Minimum Green & Pure `src/movierating/`)

- Hiện thực mã tối thiểu trong `src/movierating/` (hoặc `ui/`) với type annotations đầy đủ cho Python 3.12+.
- Tuyệt đối không làm yếu test đã duyệt ở Gate 2.

### 4. Giai đoạn 4: REVIEW (`.agents/skills/preflight-audit/SKILL.md`)

- Chạy `uv run ruff check .`, `uv run ruff format --check .`, và `uv run pytest -v <touched-tests...>`.
- Soi Diff: Scope creep, Test Immutability, Anti-Illusion, Fail-Closed, Anti-Leakage (`FORBIDDEN_LEAKAGE_COLUMNS` & `as-of t₀`) và Contract conformance.
- **GATE 3 (DEV CODE AUDIT APPROVAL):** Trình handoff và DỪNG LẠI chờ Dev duyệt.

### 5. Giai đoạn 5: VERIFY (Quality Gates & Gate 4 Evidence)

- Chạy bộ chuẩn khớp `.github/workflows/ci.yml`:
  - `uv run ruff check .` & `uv run ruff format --check .` (`0` errors)
  - `uv run pytest -v` (`100%` PASS)
  - Kiểm tra `tests/test_contracts.py` & các anti-leakage tests trong `tests/test_features.py` (`0` violations)
- **GATE 4 (DEV VERIFICATION ACCEPTANCE):** Nghiệm thu hoàn tất trước khi merge PR.

### 6. Giai đoạn 6: REMEMBER (`.agents/skills/session-checkout/SKILL.md`)

- Chạy `/checkout` cuối phiên để cập nhật `.scratch/checkpoints/<branch-slug>.md` và xuất Daily Report 4 trường.

### 7. Giai đoạn 7: IMPROVE (Gate 5)

- Chỉ kích hoạt 5-Whys RCA khi lọt lỗi hoặc cùng 1 lớp lỗi bị trả về Gate 3 >= 2 lần.
- Thứ tự ưu tiên khóa lỗi: **`ruff`/`pytest`/CI > Skill update > Playbooks/Rules**.
