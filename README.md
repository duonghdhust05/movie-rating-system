# Movie Rating Prediction System (2026–2027)

Hệ thống dự đoán điểm IMDb **trước hoặc tại thời điểm phát hành (`t₀`)** cho phim điện ảnh mới theo kiến trúc **End-to-End Multimodal ML System (v3.0 — Frozen Jina v5 Nano × TabM)**: IMDb TSV Ingestion $\rightarrow$ Feature Engineering `as-of t₀` (**38 Tabular + 2 Raw Text**) & Cohort Audit (`>= 100` votes) $\rightarrow$ Frozen Jina v5 Nano + TabM (`E01_TabM` / `E02_Jina_TabM`) $\rightarrow$ Split Conformal 80% & Explainability $\rightarrow$ FastAPI & Streamlit UI.

> **Cập nhật kiến trúc v3.0 (2026-12-09):** Khai thác trọn vẹn 16 trường chuẩn IMDb (4 tệp `.tsv.gz`, không dùng plot/review/API trả phí) thành **45 cột** (`data/processed/imdb_processed.parquet` — 5 metadata + 38 tabular + `primary_title` + `movie_text`) đồng bộ **0 sai lệch** với [IMDb_Rating_Jina_TabM.ipynb](notebooks/IMDb_Rating_Jina_TabM.ipynb). Gói model thật đã được cơ cấu vào `models/IMDb_Model_Handover/`, `data/processed/evaluation_data.npz` và `docs/reports/model_comparison.csv`. Toàn bộ kế hoạch cũ (`v1.0` & `v2.0`) lưu tại [expired/README.md](expired/README.md).

---

> [!IMPORTANT]
> ## Đầu việc khẩn trương cần hoàn thành trước Code Freeze — TV4 & TV5
>
> **TV1, TV2 và TV3 đã hoàn tất bàn giao** (DB chuẩn, `imdb_processed` 0-skew vs notebook, gói model `models/IMDb_Model_Handover/` và `data/processed/evaluation_data.npz` đã sẵn sàng, test chạy thật trên checkpoint `E01_TabM.pt` đạt `234 ms`). Để chốt **`v1.0-code-freeze`** và chuyển sang **Setup → Demo thử → Deploy thật → Báo cáo**, **TV4** và **TV5** cần hoàn thành gấp các mục sau *(xem đặc tả chi tiết & tiêu chí DoD tại [docs/HANDOVER_CHECKLIST_TV4_TV5.md](docs/HANDOVER_CHECKLIST_TV4_TV5.md))*:
>
> ### TV4 — Evaluation, XAI & MLOps (`Tran Sy Nguyen`)
> *Lưu ý: Model chính thức là **PyTorch TabM + Frozen Jina v5 Nano (`E02_Jina_TabM.pt`)**, dữ liệu chấm điểm đặt sẵn tại `data/processed/evaluation_data.npz` & `models/IMDb_Model_Handover/`.*
> - [ ] **`TV4-1` · Conformal 80% (`conformal.py`):** Hiệu chỉnh Split Conformal trên phần dư `Val 2024` ($\alpha = 0.20$), xuất **`models/IMDb_Model_Handover/conformal_calibration.json`** (`{"q_hat": ..., "coverage": 0.80}`) để `IMDbRatingPredictorAdapter` nạp tự động; kiểm chứng Empirical Coverage trên `Test 2025` đạt `[75.0%, 85.0%]`.
> - [ ] **`TV4-2` · XAI Local & Global (`xai.py`):** Cài `build_explainer()` + `explain_single(top_k=5)` để **gỡ `1 xfailed` cuối cùng** ở `test_shap_explain_single_matches_prediction` (đưa toàn repo về **`0 xfailed`**); xuất **`docs/reports/shap_summary.png`** cho `E02_Jina_TabM` trên `Test 2025` để hiển thị trên Tab 2 UI.
> - [ ] **`TV4-3` · MLflow PyTorch Handover (`registry.py`):** Bổ sung `log_handover_run()` log gói `models/IMDb_Model_Handover/` (`mlflow.log_artifacts`), kiểm tra leakage trên `selected_features.json` và chạy Model Gate `promote_to_production()` (`>= 5%` MAE so với `ConstantMedianBaseline`).
> - [ ] **`TV4-4` · Test 2025 Slices & Top-20 Error Analysis (`error_analysis.py`):** Chạy `evaluate_by_slices()` + `export_top_errors(top_n=20)` trên `Test 2025`, xuất `docs/reports/test_2025_evaluation.json`, `test_2025_slices.csv`, `top20_errors_test2025.csv`.
> - [ ] **`TV4-5` · Data Drift KS-Test (`drift.py`):** Cài `compute_feature_drift()` (`ks_2samp`) trên **10 biến số liên tục** (`runtime`, 4 biến history, 5 biến `AGE_COLUMNS`), xuất `docs/reports/drift_report.json` + unit tests.
> - [ ] **`TV4-6` · Prospective Live Evaluation (`prospective.py`):** Cài `evaluate_prospective_predictions(db_conn, min_num_votes=100)`, phối hợp TV5/TV1 chạy trên `10–20` phim mới 2026 và xuất `docs/reports/prospective_eval_2026.csv`.
>
> ### TV5 — Backend API, Web UI, Docker & CI (`Vu Nhat Minh Duong`)
> - [x] **`TV5-1` · Đồng bộ `pyproject.toml` & `uv.lock` *(Đã hoàn tất)*:** Đã bổ sung `tabm==0.0.3`, `peft>=0.15.2`, `matplotlib>=3.9` vào `pyproject.toml`, thêm `"notebooks"` vào `[tool.ruff].extend-exclude`, chạy `uv lock` và kiểm chứng `uv sync --frozen`.
> - [ ] **`TV5-2` · Thống nhất `DATABASE_URL` mặc định:** Đồng bộ `config.py` và `.env.example` về `duckdb:///data/processed/movierating.duckdb` (khớp `docker-compose.yml` và file DB thật); xác nhận `USE_MOCK=false` tự động nạp `models/IMDb_Model_Handover/E02_Jina_TabM.pt`.
> - [ ] **`TV5-3` · Tiếng Anh 100% ở cảnh báo API & Ảnh EDA cho Tab 2 UI:** Dịch 4 chuỗi warning còn tiếng Việt trong `src/movierating/serving/service.py` sang tiếng Anh cho đồng nhất với `ui/app.py`; chạy `generate_eda_reports()` xuất đủ `docs/reports/eda_*.png`.
> - [ ] **`TV5-4` · Tinh chỉnh Docker Compose cho PyTorch + Jina v5 Nano:** Mount volume cache HuggingFace (`./.cache/huggingface:/root/.cache/huggingface`) và tăng `healthcheck.start_period` của service `api` lên **`120s`** trong `docker-compose.yml`; đo RAM cụm qua `docker stats`.
> - [ ] **`TV5-5` · Sạch format & mở rộng CI (`ci.yml`):** Chạy `ruff format` trên `imdb_tsv.py` & `snapshot_job.py`; mở rộng `ruff format --check` trong `.github/workflows/ci.yml` phủ toàn bộ `src/ ui/ tests/` và đạt **`0 failed, 0 xfailed, 0 skipped`**.
> - [ ] **`TV5-6` · Demo & Test E2E Production (`USE_MOCK=false`):** Chạy `docker compose up --build` trên ≥ 2 máy, kiểm chứng đủ 4 kịch bản trên `http://localhost:8501` (veteran `tt15398776`, phim mới/debut 2026, lỗi `404`, Tab 2 Analytics & Tab 3 Live Tracking), ghi lại latency & chụp ảnh báo cáo.

---

## Kiến trúc hệ thống & Luồng phối hợp 5 thành viên

```mermaid
flowchart LR
  TV1["TV1: Data Engineering<br/>(IMDb TSV 4 files, DuckDB,<br/>On-demand + people_meta)"]
  TV2["TV2: Data Prep & 38+2 Features<br/>(38 Tabular + 2 Text, 0-Skew,<br/>Cohort Audit >=100)"]
  TV3["TV3: EDA & Jina+TabM Modeling<br/>(EDA, 38->35 Prep, Jina 256d,<br/>E01_TabM & E02_Jina_TabM)"]
  TV4["TV4: Eval, XAI & MLOps<br/>(Metrics, MLflow Gate, Conformal 80%,<br/>XAI, Drift 10 cols & Live Eval)"]
  TV5["TV5: Backend API, UI & Ops<br/>(FastAPI + TV3 Adapter, English UI,<br/>Docker Compose, 3-Tier CI)"]

  TV1 -->|"DuckDB 16 truong IMDb<br/>(TV1_TV2_IMDB_FIELDS.md)"| TV2
  TV2 -->|"imdb_processed.{parquet,csv}<br/>(54,456 x 45) + PeopleHistoryIndex"| TV3
  TV3 -->|"IMDb_Model_Handover/<br/>(E01_TabM & E02_Jina_TabM)"| TV4
  TV4 -->|"conformal_calibration.json<br/>+ MLflow Gate + XAI/Reports"| TV5
  TV1 -.->|"fetch_movie_ondemand()"| TV5
  TV2 -.->|"transform_single_movie() (40 cols)"| TV5
```

---

## Cấu trúc Repository & Phân quyền sở hữu (Ownership)

```text
movie-rating-system/
├─ pyproject.toml                    # Dependencies, ruff (exclude expired/), pytest (Chung)
├─ .env.example                      # Mẫu biến môi trường (Chung)
├─ Dockerfile                        # Đóng gói container (TV5)
├─ docker-compose.yml                # Khởi chạy api + ui + mlflow (TV5)
├─ .github/workflows/ci.yml          # CI 3 tầng: lint/format -> unit/contracts -> ml_invariants (TV5)
├─ notebooks/
│  └─ IMDb_Rating_Jina_TabM.ipynb    # Notebook thực nghiệm & xuất model gốc của TV3 (chuẩn 13 mục)
├─ data/
│  ├─ raw/                           # 4 tệp IMDb Non-Commercial TSV (.tsv.gz) (TV1)
│  ├─ sample/                        # TV1_TV2_IMDB_FIELDS.md (16 trường chuẩn TV1 -> TV2)
│  └─ processed/                     # movierating.duckdb, imdb_processed.{parquet,csv}, evaluation_data.npz, imdb_features_tv3.parquet
├─ models/                           # people_history_*, IMDb_Model_Handover/{E01_TabM,E02_Jina_TabM}.pt + .npz + inference.py
├─ docs/
│  ├─ SRS.md                         # Đặc tả yêu cầu phần mềm v3.0 (22 FRs / 19 NFRs / RTM)
│  ├─ HANDOVER_CHECKLIST_TV4_TV5.md  # Checklist bàn giao chi tiết chốt Code Freeze cho TV4 & TV5
│  ├─ feature_description.md         # Từ điển chính thức 45 cột (5 metadata + 38 tabular + 2 text)
│  ├─ adr/                           # Lịch sử quyết định kiến trúc (v1.0 -> v2.0 -> v3.0) & delete-zone
│  ├─ reports/                       # cohort_threshold_* (TV2), model_comparison/test_results/validation_results (TV3), XAI/Drift/Test2025 (TV4)
│  └─ playbooks/                     # Bộ Playbook & WBS chi tiết cho 5 thành viên (v3.0)
├─ expired/                          # Lưu trữ kế hoạch & mã nguồn v1.0 & v2.0 cũ (chỉ đọc)
├─ src/movierating/
│  ├─ config.py                      # Hằng số chung & FORBIDDEN_LEAKAGE_COLUMNS (Chung)
│  ├─ schemas.py                     # Pydantic v2 schemas cho Prediction API Contract (Chung)
│  ├─ storage/                       # DuckDB/PostgreSQL schema (db.py) (TV1)
│  ├─ ingestion/                     # imdb_tsv.py, ondemand.py, snapshot_job.py (TV1)
│  ├─ preparation/                   # cleaners.py, cohort.py, history_features.py, transformer.py (TV2)
│  ├─ modeling/                      # eda.py, preprocessing.py, embeddings.py, baselines.py, train.py, inference.py (TV3)
│  ├─ evaluation/                    # metrics.py, registry.py, conformal.py, xai.py, error_analysis.py, drift.py, prospective.py (TV4)
│  └─ serving/                       # FastAPI (api.py) & Mock/Real + IMDbRatingPredictorAdapter (service.py) (TV5)
├─ ui/
│  └─ app.py                         # Giao diện Streamlit 3 tab tiếng Anh (TV5)
└─ tests/                            # 3-Tier Pipeline Gate (111 passed, 1 strict-xfail của TV4)
   ├─ unit/                          # Unit tests (cleaners, history/cohort, ingestion, modeling_tv3, metrics/registry)
   ├─ contracts/                     # Hợp đồng biên (config/schemas, DB, 45-col feature table, API, real E2E)
   └─ ml_invariants/                 # Anti-leakage, train-serving skew + Cell 6 SQL parity, dirty-data, determinism, TabM smoke
```

---

## Trạng thái Tiến độ 5 Thành viên (`2026-12-09`)

> **Tài liệu điều phối chốt Code Freeze:** [Checklist Bàn giao TV4 & TV5](docs/HANDOVER_CHECKLIST_TV4_TV5.md) | [SRS v3.0](docs/SRS.md) | [Từ điển 45 cột](docs/feature_description.md)

| Thành viên | Mã WBS & Yêu cầu SRS | Hạng mục chính | Trạng thái | Tài liệu |
| :--- | :--- | :--- | :---: | :--- |
| **TV1** *(Tran Tien Dung)* | `W1.1–W1.5` (`FR-DE-01..04`) | DB schema, 4 tệp IMDb TSV (`236,029` phim raw), `ondemand.py` (kèm `writer` & `people_meta`), `snapshot_job.py` | **95% Verified** *(còn chạy live snapshot cùng TV4)* | [Playbook TV1](docs/playbooks/TV1_data_engineering.md) |
| **TV2** *(Ha Duc Duong)* | `W2.1–W2.5` (`FR-DP-01..05`) | Pipeline **38 tabular + 2 text** (`54,456 × 45`, 0 skew vs Cell 6 TV3), `PeopleHistoryIndex` + `people_meta`, Cohort Audit `>= 100` | **100% Verified (5/5 FRs)** | [Playbook TV2](docs/playbooks/TV2_data_prep_features.md), [feature_description.md](docs/feature_description.md) |
| **TV3** *(Lang Hong Nguyet Anh)* | `W3.1–W3.5` (`FR-ML-01..04`) | Cơ cấu `modeling/` (6 module Jina v5 Nano × TabM), bàn giao xong `models/IMDb_Model_Handover/` + `evaluation_data.npz` + `docs/reports/model_comparison.csv` (**Test 2025 `E02_Jina_TabM` MAE `0.78583`, R² `0.42766`**) | **100% Verified (4/4 FRs)** | [Playbook TV3](docs/playbooks/TV3_eda_modeling.md), [model_comparison.csv](docs/reports/model_comparison.csv) |
| **TV4** *(Tran Sy Nguyen)* | `W4.1–W4.6` (`FR-EV-01..05`) | Đã xong `metrics.py` & `registry.py` (sklearn); **cần hoàn thiện gấp `TV4-1..TV4-6`** (`conformal.py`, `xai.py`, `log_handover_run`, `error_analysis.py`, `drift.py`, `prospective.py`) | **~35% — Cần gấp** | [Checklist TV4/TV5](docs/HANDOVER_CHECKLIST_TV4_TV5.md), [Playbook TV4](docs/playbooks/TV4_eval_xai_mlops.md) |
| **TV5** *(Vu Nhat Minh Duong)* | `W5.1–W5.4` (`FR-SV-01..04`) | Đã xong FastAPI + `IMDbRatingPredictorAdapter` + English Streamlit UI 3 tab + `TV5-1` (`pyproject.toml`/`uv.lock`); **cần hoàn thiện gấp `TV5-2..TV5-6`** (`DATABASE_URL`, English API warnings, Docker HF cache, CI & Demo `USE_MOCK=false`) | **~85% — Cần gấp** | [Checklist TV4/TV5](docs/HANDOVER_CHECKLIST_TV4_TV5.md), [Playbook TV5](docs/playbooks/TV5_api_ui_integration.md) |

---

## Quickstart (Chạy thử & Kiểm tra 3-Tier Pipeline Gate)

1. **Cài đặt dependencies:**
   ```bash
   cp .env.example .env
   uv sync --frozen
   ```
2. **Rebuild bộ dữ liệu chuẩn 45 cột (38 tabular + 2 text) từ DuckDB:**
   ```bash
   uv run python -m movierating.preparation.transformer --db-url duckdb:///data/processed/movierating.duckdb
   ```
3. **Chạy 3-Tier Pipeline Gate:**
   ```bash
   uv run ruff check src tests ui
   uv run pytest tests/ -v
   ```
4. **Chạy thử Backend API & Web UI:**
   ```bash
   # Terminal 1: FastAPI (Mock hoặc Production theo USE_MOCK trong .env)
   uv run uvicorn movierating.serving.api:app --reload --port 8000

   # Terminal 2: Streamlit UI (English, 3 Tabs)
   uv run streamlit run ui/app.py
   ```
   Mở trình duyệt tại `http://localhost:8000/docs` (Swagger API) hoặc `http://localhost:8501` (Web UI).
