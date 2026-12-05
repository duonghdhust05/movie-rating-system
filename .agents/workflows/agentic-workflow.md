---
description: Quy trình Kỹ nghệ Agent Có Giám sát cho Python ML theo chuẩn Pipeline Gate + Behavioral Eval (RED -> GREEN -> REFACTOR -> GATE)
argument-hint: "[tên tính năng | WBS | mô tả yêu cầu]"
---

# Quy trình Kỹ nghệ Agent Có Giám sát (Pipeline Gate + Behavioral Eval — Python ML)

> **Authority:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](../../docs/playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md), [config.py](../../src/movierating/config.py), [schemas.py](../../src/movierating/schemas.py) & [`.agents/skills/`](../skills/)
> **Mô hình phối hợp:** Developer là Người gác cổng (Architect & Gatekeeper); AI là Động cơ thi công chính xác cao.

Chu trình khép kín: `Plan -> RED (3-Tier) -> GREEN (Correctness First) -> REFACTOR & Behavioral Eval -> Pipeline Gate Review -> Verify -> Remember -> Improve`.

---

## 5 NGUYÊN TẮC CHỈ ĐẠO (NORTH STAR)

1. **Agent-First:** Thu hẹp phạm vi vào seam kỹ thuật hẹp (<= 4 files). Không đọc `.venv/`, `data/raw/`, `models/`, hoặc binary artifacts lớn.
2. **Pipeline Gate + Behavioral Eval (3-Tier TDD):** Với tác vụ T2, test 3 tầng (`tests/unit/`, `tests/contracts/`, `tests/ml_invariants/`) phải FAIL ĐỎ đúng assertion trước khi viết code sản xuất.
3. **Security-First & Fail-Closed:** Validate I/O qua `src/movierating/schemas.py` & `src/movierating/config.py`. Cấm `fillna(0)` cho ngân sách/runtime/rating, cấm `except: pass`, cấm phát sinh `Inf/-Inf` và cấm rò rỉ cột trong `FORBIDDEN_LEAKAGE_COLUMNS`.
4. **Pure `src/movierating/` & Zero Train-Inference Skew:** Toàn bộ logic dữ liệu, feature, modeling, evaluation nằm trong `src/movierating/`; batch train và API `POST /predict` dùng chung `FeatureTransformer` (khớp cả Schema lẫn giá trị số) và tuân thủ `as-of t₀`.
5. **Plan Before Execute:** Luôn lập Micro-Plan (<= 60 dòng) theo `plan-drift` và dừng chờ Dev duyệt tại Gate 1.

---

## CÁC GIAI ĐOẠN THỰC HIỆN & CỔNG KIỂM SOÁT

### 1. Giai đoạn 1: PLAN (`.agents/skills/plan-drift/SKILL.md`)

- Kiểm tra `git status -sb`, `git rev-parse --short HEAD`, `uv run pytest tests/contracts/ -v` (khi chạm contract/schema), và quét `git grep` trên `src/movierating/`, `ui/`, `tests/`.
- Xuất bản Micro-Plan (<= 60 dòng) kèm Verification Plan (`pack-ml-eval.md` cho T2).
- **GATE 1 (DEV PLAN APPROVAL):** DỪNG LẠI chờ Dev duyệt trước khi sửa file.

### 2. Giai đoạn 2: RED — 3-Tier Adversarial & Contract Gate (`.agents/skills/adversarial-tdd/SKILL.md`)

- Nạp `.agents/skills/adversarial-tdd/packs/pack-ml-eval.md`.
- Viết Living Spec Probes (`[AC-XX][ProbeType]`) đúng 3 tầng:
  - **Tầng 1 (`tests/unit/`):** Công thức feature, parse ngày giờ/chuỗi, mapping danh mục, xử lý missing value; cấm mock API nội bộ pandas/polars/spark.
  - **Tầng 2 (`tests/contracts/`):** Khóa chặt tên cột, `dtype`, miền giá trị hợp lệ, tỷ lệ null tối đa, zero `Inf`, DB/API/Pydantic contracts.
  - **Tầng 3 (`tests/ml_invariants/`):** Đủ 4 trụ cột **Anti-Leakage**, **Train-Serving Skew (Schema + Value Parity)**, **Dirty & Edge Data Resilience**, **Determinism & Idempotency**.
- Chạy `uv run pytest -v <test-files>` chứng minh FAIL ĐỎ đúng assertion.
- **GATE 2 (DEV RED TEST VERIFICATION):** Xuất bảng `AC -> Tier -> Test -> RED` và DỪNG LẠI chờ Dev duyệt.

### 3. Giai đoạn 3: GREEN — Correctness First & Self-Verification

- **Ưu tiên rõ ràng & đúng logic trước (Correctness First):** Hiện thực mã sạch, dễ đọc, có đủ type annotations Python 3.12+ trong `src/movierating/` (hoặc `ui/`). Chưa tối ưu sớm ở bước này.
- **Test Immutability Lock:** Tuyệt đối không xóa, skip hay làm yếu test đã duyệt ở Gate 2.
- **Tự xác minh tuần tự trước khi sang REFACTOR:**
  1. `uv run pytest tests/unit/ -v`
  2. `uv run pytest tests/contracts/ -v`
  3. `uv run pytest tests/ml_invariants/ -v`

### 4. Giai đoạn 4: REFACTOR & BEHAVIORAL EVAL (Bắt buộc trước Review)

Chỉ chạy sau khi 100% test 3 tầng đã XANH. Hoàn thiện chất lượng công nghiệp mà không phá vỡ hành vi:
- **Vectorization & I/O Hygiene:** Rà loại bỏ vòng lặp Python nóng (`iterrows`, `apply(axis=1)`, `to_dict(orient="records")` trên bảng lớn), ưu tiên thao tác vectorized (`numpy`/`pandas`/`duckdb`) và kiểm soát latency.
- **Chuẩn `fit()` / `transform()`:** Tách rõ pha học trạng thái (`fit` chỉ trên train) với pha biến đổi thuần (`transform` không đổi state, không side-effect I/O ẩn).
- **Downstream Smoke Check:** Overfit 1 mini-batch nhỏ (`n = 32..64`) với model downstream (`LGBMRegressor` + tuyến tính/gradient) lấy input trực tiếp từ feature pipeline để chứng minh feature có tín hiệu thật, không lệch index, và không sinh `NaN`/`Inf` loss hoặc gradient.
- **Behavioral Eval:** Kiểm tra zero-variance feature guard, directional/perturbation sanity, SHAP additivity, Conformal bounds, và serialization round-trip (`joblib`).
- Chạy lại toàn bộ 3 tầng test sau refactor để đảm bảo zero regression.

### 5. Giai đoạn 5: REVIEW — Mechanical Pre-Flight & Pipeline Gate (`.agents/skills/preflight-audit/SKILL.md`)

- Chạy `uv run ruff check .`, `uv run ruff format --check .`, và 3 tầng `uv run pytest -v`.
- Soi Diff: Scope creep, Test Immutability, Anti-Illusion, Fail-Closed, Anti-Leakage, Vectorization & `fit`/`transform` discipline, Behavioral Smoke Check.
- **GATE 3 (DEV CODE AUDIT APPROVAL):** Trình handoff và DỪNG LẠI chờ Dev duyệt.

### 6. Giai đoạn 6: VERIFY (CI Pipeline Gate & Gate 4 Evidence)

- Chạy bộ chuẩn khớp `.github/workflows/ci.yml`:
  - `uv run ruff check .` & `uv run ruff format --check .` (`0` errors)
  - `uv run pytest tests/unit/ tests/contracts/ -v` (`100%` PASS)
  - `uv run pytest tests/ml_invariants/ -v` (`100%` PASS, `0` leakage / skew / smoke failures)
- **GATE 4 (DEV VERIFICATION ACCEPTANCE):** Nghiệm thu hoàn tất trước khi merge PR.

### 7. Giai đoạn 7: REMEMBER & IMPROVE (Gate 5)

- Chạy `/checkout` cuối phiên (`.agents/skills/session-checkout/SKILL.md`) để cập nhật `.scratch/checkpoints/<branch-slug>.md` và xuất Daily Report.
- Chỉ kích hoạt 5-Whys RCA khi lọt lỗi hoặc cùng 1 lớp lỗi bị trả về Gate 3 >= 2 lần. Thứ tự khóa lỗi: **`ruff`/`pytest`/CI > Skill update > Playbooks/Rules**.
