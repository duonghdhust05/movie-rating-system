# Master Guide & WBS Tổng Thể — Kế hoạch 1-Config IMDb 33 Features (2026–2027)

> **Dành cho ai?** Toàn bộ 5 thành viên dự án **Movie Rating Prediction System** (TV1–TV5).  
> **Tài liệu đặc tả chuẩn (22 FRs / 19 NFRs / RTM):** Xem [SRS.md](../SRS.md) (`v2.0.0`).  
> **Mô tả 33 Features chuẩn:** Xem [feature_description.md](../feature_description.md) | **Bằng chứng ngưỡng `>= 100` (TV2):** [cohort_threshold_report.md](../reports/cohort_threshold_report.md).  
> **Lưu trữ kế hoạch v1.0 cũ (đa nguồn 92 cột + Ablation):** Xem [expired/README.md](../../expired/README.md).

---

## Phần A — Tổng quan Hệ thống & Phân xưởng 5 Thành viên

### 1. Bài toán thực tế
Trước khi một bộ phim điện ảnh ra mắt (hoặc chưa có đủ lượt vote IMDb), ta biết các thông tin hợp lệ tại mốc `t₀`: *thời lượng (`runtime_minutes`), các thể loại (`genres`), lịch sử đạo diễn và top-3 diễn viên chính trước năm phát hành*.

Hệ thống trả lời câu hỏi:
> **"Từ đúng 33 đặc trưng IMDb sạch tại mốc `t₀`, bộ phim này có khả năng đạt khoảng mấy điểm IMDb (vd `6.80 ± 0.70`, khoảng tin cậy 80%), và 5 yếu tố nào kéo điểm lên/xuống?"**

### 2. Kiến trúc 5 phân xưởng (1-Config IMDb 33 Features)

```mermaid
flowchart LR
  TV1["TV1: Data Engineering<br/>(FR-DE-01..04)"]
  TV2["TV2: Data Prep & 33 Features<br/>(FR-DP-01..05)"]
  TV3["TV3: EDA & Modeling - 1 Config<br/>(FR-ML-01..04)"]
  TV4["TV4: Eval, XAI & MLOps<br/>(FR-EV-01..05)"]
  TV5["TV5: API, Web UI & Ops<br/>(FR-SV-01..04)"]

  TV1 -->|"DuckDB 16 truong IMDb<br/>(TV1_TV2_IMDB_FIELDS.md)"| TV2
  TV2 -->|"imdb_processed.{parquet,csv}<br/>(54,456 x 33) + PeopleHistoryIndex"| TV3
  TV3 -->|"4 Models + Optuna Best Model<br/>(MLflow Runs)"| TV4
  TV4 -->|"Production Model (MLflow)<br/>+ SHAP + Conformal 80%"| TV5
  TV1 -.->|"fetch_movie_ondemand()"| TV5
  TV2 -.->|"FeatureTransformer.transform_single_movie()"| TV5
```

---

## Phần B — Bộ 4 Hợp đồng Biên Chính thức (SRS v2.0 Contracts)

### Contract 1 — Mốc thời gian `t₀` & Cohort Filter
- `PREDICTION_OFFSET_DAYS = 0` (hỗ trợ truyền `as_of_date` động cho Prospective Eval `T-7`).
- `MIN_RELEASE_YEAR = 2015`, `MIN_NUM_VOTES = 100` (áp dụng nhất quán ở cả lọc cohort lẫn `history_features`, đã chứng minh định lượng bởi TV2 tại [cohort_threshold_report.md](../reports/cohort_threshold_report.md)).
- **Temporal Split khóa chặt:** `train <= 2023` (42,654) | `val == 2024` (5,056) | `test == 2025` (4,278 — **khóa kín, chấm 1 lần**) | `prospective >= 2026` (2,468).

### Contract 2 — Raw Data Contract (TV1 → TV2)
- Nguồn chính chủ: 4 tệp `.tsv.gz` tại `https://datasets.imdbws.com/` (`title.basics`, `title.ratings`, `title.principals`, `name.basics`).
- Đúng **16 trường IMDb chuẩn** trong [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md), lưu trong DuckDB (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `predictions` — [db.py](../../src/movierating/storage/db.py)).

### Contract 3 — Processed Feature Table Contract (TV2 → TV3 & TV4 & TV5)
- Tệp bàn giao duy nhất: **`data/processed/imdb_processed.parquet`** (1.10 MB) & **`data/processed/imdb_processed.csv`** (5.85 MB) + **`data/processed/imdb_feature_schema.json`**.
- **5 cột Metadata (KHÔNG đưa vào `X`):** `tconst`, `release_year`, `split`, `target_rating` ($y$), `eval_num_votes` (chỉ dùng đánh giá lát cắt / `sample_weight`).
- **33 cột Feature `X` hợp lệ tại `t₀`:**
  1. `runtime_minutes` (1 cột, lọc `[30, 360]`, ngoài biên → `NaN`)
  2. `genre_Action` .. `genre_Western` (26 cột multi-hot `0/1`)
  3. `director_prev_movies_count`, `director_prev_avg_rating`, `is_debut_director`, `cast_top3_prev_movies_sum`, `cast_top3_prev_avg_rating`, `is_debut_cast` (6 cột lịch sử `as-of t₀`, debut giữ `NaN`)
- **Cột cấm (`FORBIDDEN_LEAKAGE_COLUMNS` + `eval_num_votes`):** Chặn cứng bằng `extract_feature_matrix()` & `assert_no_forbidden_columns()` trong [cohort.py](../../src/movierating/preparation/cohort.py).

### Contract 4 — Prediction API Contract (TV1/TV2/TV4 ↔ TV5)
- `GET /health` → `{"status": "ok", "mode": "mock" | "production"}`
- `POST /predict` (`PredictRequest` yêu cầu `imdb_id` hoặc `title`, tùy chọn `release_year`, `as_of_date`) → `PredictResponse` (`predicted_rating ∈ [1, 10]`, `confidence_interval` 80%, Top-5 `top_factors` thuộc 33 cột, `model_version`, `data_source`, `warnings`), lỗi `404` / `422` / `503`.
- `GET /predictions/history?limit=50` → danh sách lịch sử từ `predictions` join `rating_snapshots`.

---

## Phần C — Setup Môi trường & Quy trình 3-Tier CI Gate

```bash
uv sync
uv run ruff check src tests ui
uv run ruff format --check src tests ui
uv run pytest tests/ -v
```
- **Quy tắc nhánh:** Không commit trực tiếp vào `main`; mỗi thành viên làm trên nhánh `feat/tv<n>-...` và mở PR.
- **3 tầng kiểm thử CI ([ci.yml](../../.github/workflows/ci.yml)):** (1) `ruff check` + `ruff format --check` → (2) `tests/unit/` + `tests/contracts/` → (3) `tests/ml_invariants/` + smoke. Cấm `@pytest.mark.skip`; trước khi đóng Wave 3 số `xfail` phải về **`0`**.

---

## Phần D — WBS Tổng Thể & Phân bổ Yêu cầu SRS v2.0 cho 5 Thành viên

| Mã WBS | Gói công việc | Chủ trì | Ánh xạ SRS (`FR` / `NFR`) | Đầu ra / Mốc kiểm chứng | Trạng thái |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **W1.1** | Khởi tạo DB contract & nạp idempotent 4 file IMDb TSV (16 trường) | **TV1** | `FR-DE-01`, `FR-DE-02`, `NFR-RL-01`, `NFR-SC-01` | `movierating.duckdb` (`236,029` phim raw, `126,036` có rating), `imdb_tv1_tv2_fields*.csv` | `Verified` |
| **W1.2** | `fetch_movie_ondemand()` tra cứu DuckDB & `snapshot_job.py` định kỳ | **TV1** | `FR-DE-03`, `FR-DE-04`, `NFR-RL-01`, `NFR-SC-01` | `ondemand.py`, `snapshot_job.py`, `test_ingestion_connectors.py` xanh | `Verified` *(Unit)* |
| **W2.1** | Làm sạch `runtime`, mã hóa 26 `genre_*`, lịch sử Cast/Crew `as-of t₀`, lọc cohort & Temporal Split | **TV2** | `FR-DP-01`, `FR-DP-02`, `FR-DP-03`, `NFR-ML-02`, `NFR-RL-03` | `cleaners.py`, `history_features.py`, `cohort.py` + `tests/ml_invariants/*` xanh | `Verified` |
| **W2.2** | Kiểm định định lượng ngưỡng `MIN_NUM_VOTES = 100` (Vote-Bin, Trade-off, History Pollution) | **TV2** | `FR-DP-04`, `NFR-ML-03` | `cohort_threshold_report.md`, `cohort_threshold_audit.{png,csv,json}`, `cohort_threshold_tradeoff.csv` | `Verified` |
| **W2.3** | Đóng gói `FeatureTransformer` 33 cột + RAM `PeopleHistoryIndex` + tài liệu 33 features | **TV2** | `FR-DP-05`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-02`, `NFR-RL-04` | `imdb_processed.{parquet,csv}`, `imdb_feature_schema.json`, `feature_description.md`, `models/people_history_*` | `Verified` |
| **W4.1** | *(Priority 1 — Unblock TV3)* `metrics.py` (`votes_col="eval_num_votes"`, Slice Audit, Model Gate) & `registry.py` (MLflow) | **TV4** | `FR-EV-01`, `FR-EV-02`, `NFR-ML-01`, `NFR-ML-07`, `NFR-OB-01` | `test_metrics_and_gate.py` gỡ `xfail` xanh, MLflow local hoạt động | `Next Priority` |
| **W3.1** | EDA 2015–2025 (4 PNG trên `imdb_processed`) + `split_by_year()` + 3 Baselines | **TV3** | `FR-ML-01`, `FR-ML-02`, `NFR-ML-02`, `NFR-RL-04` | `docs/reports/eda_*.png`, gỡ `xfail` TV3 xanh | `Ready` |
| **W3.2** | So sánh 4 họ mô hình trên **1 config 33 features** (`Val 2024`) + Optuna Tuning (`>= 30` trials) | **TV3** | `FR-ML-03`, `FR-ML-04`, `NFR-ML-01`, `NFR-RL-04` | `model_comparison.csv`, `models/best_model.joblib`, MLflow runs | `Ready (sau W4.1)` |
| **W4.2** | Conformal Prediction 80% (`MAPIE`) + SHAP (`explain_single` Top-5 & `shap_summary.png`) | **TV4** | `FR-EV-03`, `FR-EV-04`, `NFR-ML-04`, `NFR-ML-05` | `conformal.py`, `xai.py` gỡ `xfail` xanh, `shap_summary.png` | `Planned (sau W3.2)` |
| **W4.3** | Chấm khóa `Test 2025` (1 lần duy nhất) + Top-20 Error Analysis + KS-test Drift (5 biến) | **TV4** | `FR-EV-05`, `NFR-ML-02`, `NFR-ML-07`, `NFR-OB-01` | `test_2025_evaluation.json`, `top20_errors_test2025.csv`, `drift_report.json` | `Planned (sau W4.2)` |
| **W5.1** | FastAPI Mock Contract + Streamlit 3 tab (đồng bộ 33 features & TV2 audit) + 3-Tier CI | **TV5** | `FR-SV-01`, `FR-SV-03`, `FR-SV-04`, `NFR-RL-02`, `NFR-MT-02` | PR #6 (`feat/tv5-api-ui-integration`) `97 passed, 4 xfailed` | `PR #6 Ready` |
| **W5.2** | `RealPredictionService` End-to-End (startup cache `< 500 ms`) + Docker Compose 1 lệnh | **TV5** | `FR-SV-02`, `FR-SV-04`, `NFR-PF-01`, `NFR-PF-03`, `NFR-PO-01`, `NFR-OB-01` | E2E test xanh, `docker compose up --build` chạy sạch | `Planned (sau W4.2)` |
| **W4.4** | Prospective Live Evaluation `2026+` (`10–20` phim) + chạy định kỳ `snapshot_job.py` | **TV4 + TV1** | `FR-DE-04`, `FR-EV-05`, `NFR-OB-01` | `prospective_eval_2026.csv` & demo Tab 3 Live Tracking | `Planned (Wave 3)` |

---

### Liên kết Playbook WBS chi tiết cho từng thành viên
- **TV1 — Data Engineering:** [TV1_data_engineering.md](./TV1_data_engineering.md)
- **TV2 — Data Prep & 33 Features:** [TV2_data_prep_features.md](./TV2_data_prep_features.md)
- **TV3 — EDA & Modeling (1 Config):** [TV3_eda_modeling.md](./TV3_eda_modeling.md)
- **TV4 — Eval, XAI & MLOps:** [TV4_eval_xai_mlops.md](./TV4_eval_xai_mlops.md)
- **TV5 — API, Web UI & Ops:** [TV5_api_ui_integration.md](./TV5_api_ui_integration.md)
