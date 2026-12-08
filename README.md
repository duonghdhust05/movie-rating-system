# Movie Rating Prediction System (2026–2027)

Hệ thống dự đoán điểm IMDb **trước hoặc tại thời điểm phát hành (`t₀`)** cho phim điện ảnh mới theo kiến trúc **End-to-End ML System** (**Single-Config IMDb 33 Features**): IMDb Ingestion $\rightarrow$ Feature Engineering `as-of t₀` & Cohort Audit (`>= 100` votes) $\rightarrow$ Temporal Modeling $\rightarrow$ Conformal 80% & SHAP Explainability $\rightarrow$ FastAPI & Streamlit UI.

> **Cập nhật phạm vi v2.0 (2026-12-08):** Dự án chốt vận hành trên **duy nhất 1 cấu hình dữ liệu chuẩn (`data/processed/imdb_processed.parquet` / `.csv` — 54,456 phim × 33 features IMDb sạch)**, bỏ Ablation đa nguồn. Toàn bộ kế hoạch và thành quả v1.0 đa nguồn cũ đã được lưu trữ nguyên trạng tại [expired/README.md](expired/README.md).

---

## Kiến trúc hệ thống & Luồng phối hợp 5 thành viên

```mermaid
flowchart LR
  TV1["TV1: Data Engineering<br/>(IMDb TSV 4 files, DuckDB,<br/>On-demand Lookup, Snapshots)"]
  TV2["TV2: Data Prep & 33 Features<br/>(Cleaners, Cohort Audit >=100,<br/>Cast/Crew History as-of t0)"]
  TV3["TV3: EDA & Modeling (1 Config)<br/>(EDA 2015-2025, 3 Baselines,<br/>4 GBDT/RF Models, Optuna)"]
  TV4["TV4: Eval, XAI & MLOps<br/>(Metrics, MLflow Gate, SHAP,<br/>Conformal 80%, Drift & Live Eval)"]
  TV5["TV5: Backend API, UI & Ops<br/>(FastAPI, Streamlit 3 Tabs,<br/>Docker Compose, 3-Tier CI)"]

  TV1 -->|"DuckDB 16 truong IMDb<br/>(TV1_TV2_IMDB_FIELDS.md)"| TV2
  TV2 -->|"imdb_processed.{parquet,csv}<br/>(54,456 x 33) + PeopleHistoryIndex"| TV3
  TV3 -->|"Trained Model Artifacts<br/>+ MLflow Runs"| TV4
  TV4 -->|"Production Model (MLflow)<br/>+ explain_single() + CI 80%"| TV5
  TV1 -.->|"fetch_movie_ondemand()"| TV5
  TV2 -.->|"transform_single_movie()"| TV5
```

---

## Cấu trúc Repository & Phân quyền sở hữu (Ownership)

```text
movie-rating-system/
├─ pyproject.toml                    # Cấu hình dependencies, ruff (exclude expired/), pytest (Chung)
├─ .env.example                      # Mẫu biến môi trường (Chung)
├─ Dockerfile                        # Đóng gói container (TV5)
├─ docker-compose.yml                # Khởi chạy api + ui + mlflow (TV5)
├─ .github/workflows/ci.yml          # CI 3 tầng: lint/format -> unit/contracts -> ml_invariants (TV5)
├─ data/
│  ├─ raw/                           # 4 tệp IMDb Non-Commercial TSV (.tsv.gz) (TV1)
│  ├─ sample/                        # TV1_TV2_IMDB_FIELDS.md (16 trường chuẩn TV1 -> TV2)
│  └─ processed/                     # movierating.duckdb, imdb_processed.{parquet,csv}, imdb_feature_schema.json (TV2)
├─ models/                           # people_history_index.joblib, people_history_latest.parquet, best_model.joblib
├─ docs/
│  ├─ SRS.md                         # Đặc tả yêu cầu phần mềm v2.0 chuẩn ISO/IEC/IEEE 29148 (22 FRs / 19 NFRs / RTM)
│  ├─ feature_description.md         # Từ điển chính thức 38 cột (5 metadata + 33 features IMDb sạch)
│  ├─ reports/                       # cohort_threshold_report.md + audit PNG/CSV/JSON (TV2), EDA/Model/SHAP (TV3/TV4)
│  └─ playbooks/                     # Bộ Playbook & WBS chi tiết ánh xạ 1-1 FR/NFR cho 5 thành viên
├─ expired/                          # Lưu trữ nguyên trạng kế hoạch & thành quả v1.0 đa nguồn 92 cột (chỉ đọc)
├─ src/movierating/
│  ├─ config.py                      # Hằng số chung & FORBIDDEN_LEAKAGE_COLUMNS (Chung)
│  ├─ schemas.py                     # Pydantic v2 schemas cho Prediction API Contract (Chung)
│  ├─ storage/                       # DuckDB/PostgreSQL schema (db.py) (TV1)
│  ├─ ingestion/                     # imdb_tsv.py, ondemand.py (DuckDB lookup), snapshot_job.py (TV1)
│  ├─ preparation/                   # cleaners.py, cohort.py, history_features.py, transformer.py (33 cols) (TV2)
│  ├─ modeling/                      # eda.py, baselines.py, train.py, tune.py (1-config) (TV3)
│  ├─ evaluation/                    # metrics.py, registry.py, conformal.py, xai.py, error_analysis.py, drift.py, prospective.py (TV4)
│  └─ serving/                       # FastAPI endpoints (api.py) & Mock/Real service (service.py) (TV5)
├─ ui/
│  └─ app.py                         # Giao diện Streamlit 3 tab (TV5)
└─ tests/                            # 3-Tier Pipeline Gate (96 passed, 4 strict-xfail chờ TV3/TV4)
   ├─ unit/                          # Unit tests (cleaners, history/cohort, ingestion, metrics/gate)
   ├─ contracts/                     # Hợp đồng biên (config/schemas, DB, 33-feature table, API)
   └─ ml_invariants/                 # Anti-leakage, train-serving skew, dirty-data, determinism, smoke
```

---

## Trạng thái WBS & Tiến độ 5 Thành viên (Cập nhật 2026-12-08)

> **Tài liệu chuẩn hóa:** [SRS v2.0 — 22 FRs / 19 NFRs / RTM](docs/SRS.md) | [Từ điển 33 Features](docs/feature_description.md) | [Báo cáo kiểm định ngưỡng `>= 100` (TV2)](docs/reports/cohort_threshold_report.md).

| Thành viên | Mã WBS & Yêu cầu SRS | Hạng mục chính | Trạng thái | Bằng chứng / Báo cáo |
| :--- | :--- | :--- | :---: | :--- |
| **TV1** *(Tran Tien Dung)* | `W1.1–W1.5` (`FR-DE-01..04`) | DB schema, nạp idempotent 4 tệp IMDb TSV (`236,029` phim raw, `126,036` có rating), `ondemand.py` DuckDB, `snapshot_job.py` | **~90% Verified** *(còn live `snapshot_job` Wave 3)* | [TV1_TV2_IMDB_FIELDS.md](data/sample/TV1_TV2_IMDB_FIELDS.md), [Playbook TV1](docs/playbooks/TV1_data_engineering.md) |
| **TV2** *(Ha Duc Duong)* | `W2.1–W2.5` (`FR-DP-01..05`) | Pipeline **33 features IMDb sạch** (`54,456` phim), `PeopleHistoryIndex` RAM (`< 5 ms`), kiểm định ngưỡng `MIN_NUM_VOTES = 100`, lưu trữ kế hoạch cũ vào `expired/` | **100% Verified (5/5 FRs)** | [feature_description.md](docs/feature_description.md), [cohort_threshold_report.md](docs/reports/cohort_threshold_report.md), [imdb_data_funnel.json](docs/reports/imdb_data_funnel.json) |
| **TV3** *(Lang Hong Nguyet Anh)* | `W3.1–W3.5` (`FR-ML-01..04`) | EDA 2015–2025 (4 PNG), `split_by_year` + 3 Baselines, so sánh 4 họ mô hình trên **1 config 33 features**, Optuna trên `Val 2024` | **Sẵn sàng triển khai** | [Playbook TV3](docs/playbooks/TV3_eda_modeling.md), [SRS §4.3](docs/SRS.md) |
| **TV4** *(Tran Sy Nguyen)* | `W4.1–W4.6` (`FR-EV-01..05`) | `metrics.py` (`votes_col="eval_num_votes"`) + MLflow Registry *(Priority 1 unblock TV3)*, Conformal 80%, SHAP, Test 2025 + Top-20 Errors + KS Drift + Prospective 2026+ | **Ưu tiên mở PR `metrics` + `registry`** | [Playbook TV4](docs/playbooks/TV4_eval_xai_mlops.md), [SRS §4.4](docs/SRS.md) |
| **TV5** *(Vu Nhat Minh Duong)* | `W5.1–W5.4` (`FR-SV-01..04`) | FastAPI Contract (`200`/`404`/`422`), Streamlit 3 tab (PR #6 sẵn sàng merge), `RealPredictionService` (Wave 2/3), Docker Compose & CI 3 tầng | **~55% hoàn thành** *(PR #6 Ready)* | [Playbook TV5](docs/playbooks/TV5_api_ui_integration.md), [SRS §4.5](docs/SRS.md) |

---

## Tài liệu Hướng dẫn & WBS chi tiết

| Phạm vi | Tài liệu | Nội dung chính |
| :--- | :--- | :--- |
| **Đặc tả yêu cầu (SRS v2.0)** | [docs/SRS.md](docs/SRS.md) | 22 FR, 19 NFR định lượng, Interface Contracts, RTM & 3 Release Gates |
| **Từ điển 33 Features** | [docs/feature_description.md](docs/feature_description.md) | Kiểu dữ liệu, tỉ lệ thiếu, logic xử lý & truy vết từ 16 cột raw IMDb |
| **Bằng chứng ngưỡng `>= 100`** | [docs/reports/cohort_threshold_report.md](docs/reports/cohort_threshold_report.md) | Vote-Bin Audit, Coverage Trade-off & History Pollution Audit (TV2) |
| **Chung cả 5 TV** | [00_MASTER_GUIDE_AND_PRE_WAVE0.md](docs/playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) | 4 Hợp đồng v2.0, WBS tổng thể 13 gói việc & Setup máy |
| **TV1 — Data Engineering** | [TV1_data_engineering.md](docs/playbooks/TV1_data_engineering.md) | WBS `W1.1–W1.5` (`FR-DE-01..04`) |
| **TV2 — Data Prep & Features** | [TV2_data_prep_features.md](docs/playbooks/TV2_data_prep_features.md) | WBS `W2.1–W2.5` (`FR-DP-01..05`) |
| **TV3 — EDA & Modeling** | [TV3_eda_modeling.md](docs/playbooks/TV3_eda_modeling.md) | WBS `W3.1–W3.5` (`FR-ML-01..04`, 1 config 33 features) |
| **TV4 — Eval, XAI & MLOps** | [TV4_eval_xai_mlops.md](docs/playbooks/TV4_eval_xai_mlops.md) | WBS `W4.1–W4.6` (`FR-EV-01..05`) |
| **TV5 — API, UI & Ops** | [TV5_api_ui_integration.md](docs/playbooks/TV5_api_ui_integration.md) | WBS `W5.1–W5.4` (`FR-SV-01..04`) |
| **Lưu trữ kế hoạch cũ v1.0** | [expired/README.md](expired/README.md) | Danh mục tài liệu, báo cáo, source & test đa nguồn 92 cột đã lưu trữ |

---

## Quickstart (Chạy thử & Kiểm tra 3-Tier Pipeline Gate)

1. **Cài đặt dependencies:**
   ```bash
   cp .env.example .env
   uv sync
   ```
2. **Rebuild bộ dữ liệu chuẩn 33 features IMDb (nếu cần tạo lại từ DuckDB):**
   ```bash
   uv run python -m movierating.preparation.transformer --db-url duckdb:///data/processed/movierating.duckdb
   ```
3. **Chạy 3-Tier Pipeline Gate (Linter + Format + Unit/Contracts/ML Invariants):**
   ```bash
   uv run ruff check src tests ui
   uv run ruff format --check src tests ui
   uv run pytest tests/ -v
   ```
   *(Lưu ý: 4 test của các module TV3/TV4 chưa triển khai dùng `@pytest.mark.xfail(strict=True, raises=NotImplementedError)` — cấm `@pytest.mark.skip`.)*
4. **Chạy thử Backend API & Web UI ở chế độ Mock (`USE_MOCK=true`):**
   ```bash
   # Terminal 1: FastAPI
   uv run uvicorn movierating.serving.api:app --reload --port 8000

   # Terminal 2: Streamlit UI
   uv run streamlit run ui/app.py
   ```
   Mở trình duyệt tại `http://localhost:8000/docs` (Swagger API) hoặc `http://localhost:8501` (Web UI).
