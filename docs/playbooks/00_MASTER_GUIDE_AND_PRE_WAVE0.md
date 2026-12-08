# Master Guide & WBS Tổng Thể — Kiến trúc v3.0 (Frozen Jina v5 Nano × TabM)

> **Dành cho ai?** Toàn bộ 5 thành viên dự án **Movie Rating Prediction System** (TV1–TV5).  
> **Tài liệu đặc tả chuẩn (22 FRs / 19 NFRs / RTM):** Xem [SRS.md](../SRS.md) (`v3.0.0`).  
> **Checklist bàn giao chốt Code Freeze cho TV4 & TV5:** Xem [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md).  
> **Mô tả 38 Tabular + 2 Text Features:** Xem [feature_description.md](../feature_description.md) | **Bằng chứng ngưỡng `>= 100` (TV2):** [cohort_threshold_report.md](../reports/cohort_threshold_report.md).  
> **Lưu trữ các kế hoạch cũ (`v1.0` đa nguồn 92 cột & `v2.0` GBDT 33 cột):** Xem [expired/README.md](../../expired/README.md).

---

## Phần A — Tổng quan Hệ thống & Phân xưởng 5 Thành viên

### 1. Bài toán thực tế
Trước khi một bộ phim điện ảnh ra mắt (hoặc chưa có đủ lượt vote IMDb), ta biết đầy đủ 16 trường IMDb hợp lệ tại mốc `t₀`: *tên phim, tên gốc, thời lượng (`runtimeMinutes`), thể loại (`genres`), lịch sử & tuổi & nghề nghiệp của đạo diễn, biên kịch và top-3 diễn viên chính*.

Hệ thống trả lời câu hỏi:
> **"Từ 38 đặc trưng bảng sạch và chuỗi ngữ cảnh nhân sự `movie_text` tại mốc `t₀`, mô hình Frozen Jina v5 Nano × TabM dự đoán bộ phim này đạt mấy điểm IMDb (kèm khoảng tin cậy Conformal 80%), và Top-5 yếu tố nào kéo điểm lên/xuống?"**

### 2. Kiến trúc 5 phân xưởng (v3.0 — Frozen Jina v5 Nano × TabM)

```mermaid
flowchart LR
  TV1["TV1: Data Engineering<br/>(FR-DE-01..04)"]
  TV2["TV2: Data Prep & 38+2 Features<br/>(FR-DP-01..05)"]
  TV3["TV3: EDA & Jina+TabM Modeling<br/>(FR-ML-01..04)"]
  TV4["TV4: Eval, XAI & MLOps<br/>(FR-EV-01..05)"]
  TV5["TV5: API, Web UI & Ops<br/>(FR-SV-01..04)"]

  TV1 -->|"DuckDB 16 truong IMDb<br/>(TV1_TV2_IMDB_FIELDS.md)"| TV2
  TV2 -->|"imdb_processed.{parquet,csv}<br/>(54,456 x 45) + PeopleHistoryIndex"| TV3
  TV3 -->|"IMDb_Model_Handover/<br/>(E01_TabM & E02_Jina_TabM)"| TV4
  TV4 -->|"conformal_calibration.json<br/>+ MLflow Gate + XAI/Reports"| TV5
  TV1 -.->|"fetch_movie_ondemand()"| TV5
  TV2 -.->|"FeatureTransformer.transform_single_movie() (40 cols)"| TV5
```

---

## Phần B — Bộ 4 Hợp đồng Biên Chính thức (SRS v3.0 Contracts)

### Contract 1 — Mốc thời gian `t₀` & Cohort Filter
- `PREDICTION_OFFSET_DAYS = 0` (hỗ trợ truyền `as_of_date` động cho Prospective Eval `T-7`).
- `MIN_RELEASE_YEAR = 2015`, `MIN_NUM_VOTES = 100` (áp dụng nhất quán ở cả lọc cohort lẫn `history_features`, chứng minh định lượng tại [cohort_threshold_report.md](../reports/cohort_threshold_report.md)).
- **Temporal Split khóa chặt:** `train <= 2023` (`42,654`) | `val == 2024` (`5,056`) | `test == 2025` (`4,278` — **khóa kín, chấm độc lập**) | `prospective >= 2026` (`2,468`).

### Contract 2 — Raw Data Contract (TV1 → TV2)
- Nguồn chính chủ: 4 tệp `.tsv.gz` tại `https://datasets.imdbws.com/` (`title.basics`, `title.ratings`, `title.principals`, `name.basics`).
- Đúng **16 trường IMDb chuẩn** trong [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md), lưu trong DuckDB (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `predictions` — [db.py](../../src/movierating/storage/db.py)).

### Contract 3 — Processed Feature Table Contract (TV2 → TV3 & TV4 & TV5)
- Tệp bàn giao chuẩn: **`data/processed/imdb_processed.parquet`** (8.22 MB) & **`data/processed/imdb_processed.csv`** (23.01 MB) + **`data/processed/imdb_feature_schema.json`** (**54,456 dòng × 45 cột**).
- **5 cột Metadata (KHÔNG đưa vào `X`):** `tconst`, `release_year`, `split`, `target_rating` ($y$), `eval_num_votes`.
- **38 cột Tabular Feature `X` hợp lệ tại `t₀`:**
  1. `runtime_minutes` (1 cột, `[30, 360]`, ngoài biên → `NaN`)
  2. `genre_Action` .. `genre_Western` (26 cột multi-hot `0/1`)
  3. 6 cột lịch sử nhân sự `as-of t₀` (`director` rank-1 & `cast` top-3 weighted pooled mean; debut giữ `NaN`)
  4. 5 cột tuổi nhân sự `AGE_COLUMNS` trong `[0, 110]` (`director_age`, `writer_age`, `cast_top3_avg_age`, `cast_top3_min_age`, `cast_top3_max_age`)
- **2 cột Raw Text (0% null, phục vụ Jina v5 Nano):** `primary_title` và `movie_text` (`Title: ... | Original title: ... | Genres: ... | Director: ... | Writer: ... | Cast: ...`).
- **Tách ma trận sạch:** `extract_feature_matrix(df)` trả **38 cột số**; `extract_feature_matrix(df, include_text=True)` và `transform_single_movie()` trả **40 cột** (`38 tabular + 2 text`) cắm thẳng vào `IMDbRatingPredictor.predict()`.

### Contract 4 — Prediction API & Model Handover Contract (TV1/TV2/TV3/TV4 ↔ TV5)
- `GET /health` → `{"status": "ok", "mode": "mock" | "production"}`
- `POST /predict` → `PredictResponse` (`predicted_rating ∈ [1, 10]`, `confidence_interval` 80% đọc từ `conformal_calibration.json`, Top-5 `top_factors` gồm tabular + `movie_text`, `model_version`, `data_source`, `warnings`), lỗi `404` / `422` / `503`.
- `GET /predictions/history?limit=50` → danh sách lịch sử từ `predictions` join `rating_snapshots`.
- Gói bàn giao model tại `models/IMDb_Model_Handover/` được `create_service()` ([api.py](../../src/movierating/serving/api.py)) tự động gắn vào `IMDbRatingPredictorAdapter` khi `USE_MOCK=false`.

---

## Phần C — Setup Môi trường & Quy trình 3-Tier CI Gate

```bash
uv sync
uv run ruff check src tests ui
uv run ruff format --check src tests ui
uv run pytest tests/ -v
```
- **Quy tắc nhánh:** Không commit trực tiếp vào `main`; mỗi thành viên làm trên nhánh `feat/tv<n>-...` và mở PR.
- **3 tầng kiểm thử CI ([ci.yml](../../.github/workflows/ci.yml)):** (1) `ruff check` + `ruff format --check` → (2) `tests/unit/` + `tests/contracts/` → (3) `tests/ml_invariants/` + smoke. Cấm `@pytest.mark.skip`; trước Code Freeze số `xfail` phải về **`0`**.

---

## Phần D — WBS Tổng Thể & Tiến độ 5 Thành viên (`2026-12-09`)

| Mã WBS | Gói công việc | Chủ trì | Ánh xạ SRS (`FR` / `NFR`) | Đầu ra / Mốc kiểm chứng | Trạng thái |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **W1.1–W1.4** | DB contract, nạp 4 tệp IMDb TSV (16 trường), `ondemand.py` (kèm `writer` & `people_meta`) | **TV1** | `FR-DE-01..03`, `NFR-RL-01`, `NFR-SC-01` | `movierating.duckdb`, `ondemand.py`, unit & contract tests xanh | `Verified` |
| **W1.5** | Chạy `snapshot_job.py` định kỳ cho phim `2026+` đã dự đoán | **TV1** | `FR-DE-04`, `NFR-RL-01` | Unit test xanh; chạy live cùng TV4 Wave 3 | `Verified (Unit)` |
| **W2.1–W2.5** | Pipeline **38 tabular + 2 text** (0 skew vs Cell 6 TV3), Cohort Audit `>= 100`, `PeopleHistoryIndex` + `people_meta` | **TV2** | `FR-DP-01..05`, `NFR-ML-02..03`, `NFR-ML-06` | `imdb_processed.{parquet,csv}` (`54,456 × 45`), `models/people_history_*`, `cohort_threshold_*` | `Verified` |
| **W3.1–W3.5** | Cơ cấu `modeling/` (`eda`, `preprocessing`, `embeddings`, `baselines`, `train`, `inference`) & xuất gói `IMDb_Model_Handover/` (`E01_TabM` & `E02_Jina_TabM`) | **TV3** | `FR-ML-01..04`, `NFR-ML-01`, `NFR-RL-04` | `test_modeling_tv3.py` & real TabM smoke xanh; Test 2025 E02 MAE `0.78583` | `Verified (Code)` |
| **W4.1–W4.2** | `metrics.py` (Slices & Gate) + `registry.py` (mở rộng log gói PyTorch Handover) | **TV4** | `FR-EV-01..02`, `NFR-ML-01`, `NFR-ML-07` | `test_metrics_and_gate.py` & `test_tv4_registry.py` xanh | `In Progress` |
| **W4.3–W4.6** | Split Conformal 80% (`conformal_calibration.json`), XAI (`shap_summary.png`, gỡ `xfail`), Test 2025 + Top-20 Errors + KS Drift (10 biến) + Prospective 2026+ | **TV4** | `FR-EV-03..05`, `NFR-ML-04..05`, `NFR-OB-01` | Xem [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md) (`TV4-1..TV4-6`) | `Next Priority` |
| **W5.1–W5.3** | FastAPI + `IMDbRatingPredictorAdapter`, Streamlit UI 3 tab **tiếng Anh**, E2E tests | **TV5** | `FR-SV-01..03`, `NFR-RL-02` | `test_api_contracts.py` & `test_real_service_e2e.py` xanh 14/14 | `Verified (Adapter)` |
| **W5.4** | Đồng bộ `pyproject.toml`/`uv.lock` (`tabm`+`peft`+`matplotlib`), `DATABASE_URL`, Docker Compose + HF cache, CI & Demo Production `USE_MOCK=false` | **TV5** | `FR-SV-04`, `NFR-PF-01..03`, `NFR-PO-01`, `NFR-MT-02` | Xem [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md) (`TV5-1..TV5-6`) | `Next Priority` |

---

### Liên kết Playbook WBS chi tiết cho từng thành viên
- **Checklist bàn giao TV4 & TV5 (chốt Code Freeze):** [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md)
- **TV1 — Data Engineering:** [TV1_data_engineering.md](./TV1_data_engineering.md)
- **TV2 — Data Prep & 38+2 Features:** [TV2_data_prep_features.md](./TV2_data_prep_features.md)
- **TV3 — EDA & Jina+TabM Modeling:** [TV3_eda_modeling.md](./TV3_eda_modeling.md)
- **TV4 — Eval, XAI & MLOps:** [TV4_eval_xai_mlops.md](./TV4_eval_xai_mlops.md)
- **TV5 — API, Web UI & Ops:** [TV5_api_ui_integration.md](./TV5_api_ui_integration.md)
