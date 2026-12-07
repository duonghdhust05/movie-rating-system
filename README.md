# Movie Rating Prediction System (2026–2027)

Hệ thống dự đoán điểm IMDb **trước hoặc tại thời điểm phát hành (`t₀`)** cho các bộ phim mới, xây dựng theo kiến trúc **End-to-End ML System** (Data Ingestion $\rightarrow$ Feature Engineering `as-of t₀` $\rightarrow$ Temporal Modeling $\rightarrow$ Conformal Interval & SHAP Explainability $\rightarrow$ FastAPI & Streamlit UI).

---

## Kiến trúc hệ thống & Luồng phối hợp 5 thành viên

```mermaid
flowchart LR
  TV1["TV1: Data Engineering<br/>(IMDb TSV, Wikidata P345,<br/>Wiki Revisions as-of t0, DB)"]
  TV2["TV2: Data Prep & Features<br/>(Entity Matching, Cleaners,<br/>Cast/Crew History as-of t0)"]
  TV3["TV3: EDA & Modeling<br/>(EDA 2015-2025, Temporal Split,<br/>LightGBM / CatBoost / Optuna)"]
  TV4["TV4: Eval, XAI & MLOps<br/>(MLflow Registry, SHAP,<br/>Conformal Interval, Live Eval)"]
  TV5["TV5: Backend API, UI & Ops<br/>(FastAPI, Streamlit UI,<br/>Docker Compose, CI/CD)"]

  TV1 -->|"Raw DB / Parquet<br/>+ fetch_movie_ondemand()"| TV2
  TV2 -->|"Feature Table as-of t0<br/>+ FeatureTransformer"| TV3
  TV3 -->|"Trained Model Artifact<br/>+ Experiment Runs"| TV4
  TV4 -->|"Production Model (MLflow)<br/>+ explain_single() + CI"| TV5
  TV1 -.->|"On-demand raw fetch"| TV5
  TV2 -.->|"transform_single_movie()"| TV5
```

---

## Cấu trúc Repository & Phân quyền sở hữu (Ownership)

Nhìn vào cây thư mục dưới đây, mỗi thành viên biết chính xác file code, file test (3 tầng Pipeline Gate) và tài liệu hướng dẫn thuộc trách nhiệm của mình:

```text
movie-rating-system/
├─ pyproject.toml                    # Cấu hình dependencies, ruff, pytest (chung)
├─ .env.example                      # Mẫu biến môi trường (chung)
├─ Dockerfile                        # Đóng gói container (TV5)
├─ docker-compose.yml                # Khởi chạy api + ui + mlflow (TV5)
├─ .github/workflows/ci.yml          # CI 3 tầng: lint/format -> unit/contracts -> ml_invariants (TV5 / Chung)
├─ scripts/
│  └─ eval_refactor_scorecard.py     # Bộ chấm điểm 4 trục (Parity, Metrics, Extensibility, Perf)
├─ data/
│  ├─ raw/                           # Dữ liệu thô IMDb TSV / Parquet (TV1)
│  ├─ sample/                        # sample_1000.parquet để dev & test nhanh (TV1)
│  └─ processed/                     # feature_table.parquet đã lọc leakage (TV2)
├─ models/                           # Model artifacts cục bộ & PCA/people_history (TV2 / TV3 / TV4)
├─ docs/
│  ├─ SRS.md                         # Đặc tả yêu cầu phần mềm chuẩn ISO/IEC/IEEE 29148 (FR/NFR/RTM cả 5 TV)
│  ├─ FEATURE_DICTIONARY.md          # Từ điển nguồn gốc & lý do thiết kế đủ 92 features cho TV3/TV4
│  ├─ adr/                           # Architecture Decision Records (ADR-0001: Multi-Source Bronze)
│  ├─ reports/                       # Báo cáo funnel, scorecard, ablation Val 2024, EDA, SHAP
│  └─ playbooks/                     # Bộ tài liệu hướng dẫn & WBS chi tiết cho 5 thành viên
├─ src/movierating/
│  ├─ config.py                      # Hằng số chung & Contracts v0.1 (TV1 / Chung)
│  ├─ schemas.py                     # Pydantic schemas cho Raw, Bronze & API Contract (Chung)
│  ├─ storage/                       # DB schema 7 bảng (gồm Bronze source_enrichment_raw) (TV1)
│  ├─ ingestion/                     # IMDb TSV, Wikidata/Extended P577, Wiki as-of t0, AKAs, On-demand, Pipeline (TV1)
│  ├─ preparation/                   # Multi-source matching, cleaners, history as-of t0, transformer, FeatureBlock plugins (TV2)
│  ├─ modeling/                      # EDA, Baselines, Train, Ablation, Optuna (TV3)
│  ├─ evaluation/                    # MLflow, Metrics, Conformal, SHAP, Drift, Live (TV4)
│  └─ serving/                       # FastAPI endpoints & Mock/Real service (TV5)
├─ ui/
│  └─ app.py                         # Giao diện Streamlit 3 tab (TV5)
└─ tests/                            # 3-Tier Pipeline Gate (131 passed, 4 strict-xfail cho TV3/TV4)
   ├─ unit/                          # Logic đơn vị & plugin (cleaners, matching, connectors, akas, wikidata_ext)
   ├─ contracts/                     # Hợp đồng biên (config/schemas, DB 7 bảng, feature_table, API)
   └─ ml_invariants/                 # Chặn leakage, train-serving skew, dirty-data, determinism, smoke
```

---

## Trạng thái WBS & Các cập nhật kiến trúc mới nhất (Cập nhật 2026-12-06)

> **Tài liệu chuẩn hóa:** [SRS v1.0 — Bộ Yêu cầu Chức năng & Phi Chức năng (FR/NFR/RTM)](docs/SRS.md) | [ADR-0001 — Multi-Source Ingestion (Bronze), Entity Resolution & Survivorship Policy](docs/adr/0001-multi-source-ingestion-and-resolution.md) (đã nghiệm thu bằng 4-Axis Scorecard tại [refactor_after_scorecard.json](docs/reports/refactor_after_scorecard.json) với `0` cảnh báo C901).

| Giai đoạn (WBS) | Hạng mục chính | Chủ trì | Trạng thái | Bằng chứng / Báo cáo |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 0** | Chốt Contracts v0.1 (`t₀=0`, `MIN_NUM_VOTES=100`, DuckDB/Parquet, API Contract) | Cả 5 TV | **Hoàn thành** | [Master Guide](docs/playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) |
| **Wave 1** | IMDb TSV (`54.456` cohort hợp lệ), Wikidata `P345`, DB schema, TDD 3 tầng, Mock API & UI | TV1, TV2, TV5 | **Hoàn thành** | [acquisition_stats.json](docs/reports/acquisition_stats.json) |
| **Wave 2A** | Refactor TV1 SOLID + **ADR-0001 Bronze `source_enrichment_raw`** (`supports_as_of`, `field_provenance`, per-source checkpoint, fault isolation) | TV1 (+ TV2) | **Hoàn thành** | [ADR-0001](docs/adr/0001-multi-source-ingestion-and-resolution.md) |
| **Wave 2B** | TV2 `FeatureTransformer` chuẩn sklearn `fit`/`transform` (single-pass, vectorized), `FeatureBlock` Protocol, `feature_table.parquet` (`54.456` phim), `0` C901 | TV2 | **Hoàn thành** | [data_funnel.json](docs/reports/data_funnel.json), [refactor_after_scorecard.json](docs/reports/refactor_after_scorecard.json) |
| **Wave 2C–2D** | Mở rộng nguồn #4 (`imdb_akas` sạch geo/festival) & nguồn #5 (**Wikidata Extended `as-of t₀` phủ 100% `54.456` phim**, `http_errors=0`) + rebuild `feature_table.parquet` **92 cột** + Ablation `Val 2024` (`MAE = 0.7819`, `-1.35%`) | TV1 + TV2 | **Hoàn thành (100% 54.456 phim)** | [wikidata_extended_stats.json](docs/reports/wikidata_extended_stats.json), [ablation_wikidata_extended_val2024.json](docs/reports/ablation_wikidata_extended_val2024.json) |
| **Wave 2E** | EDA 2015–2025, Baseline vs LightGBM/CatBoost/XGBoost, Optuna trên `Val 2024` (Mốc 92 cột hiện tại: `MAE = 0.7819`, `RMSE = 1.0521`, `R² = 0.4440`) | TV3 | **Tiếp theo (Sẵn sàng nhận bàn giao)** | [Playbook TV3](docs/playbooks/TV3_eda_modeling.md), [SRS §4.3](docs/SRS.md) |
| **Wave 2F** | `metrics.py` + MLflow Registry (PR Wave 1 unblock TV3), Model Gate, SHAP, Conformal 80%, Error Analysis trên `Test 2025` | TV4 | **Tiếp theo (Ưu tiên PR `metrics` + `registry`)** | [Playbook TV4](docs/playbooks/TV4_eval_xai_mlops.md), [SRS §4.4](docs/SRS.md) |
| **Wave 3** | `RealPredictionService` (tối ưu index `people_history` `< 60ms`), Docker Compose, `snapshot_job`, Prospective Live Eval 2026+ | TV5, TV4, TV1 | **Chưa bắt đầu** | [Playbook TV5](docs/playbooks/TV5_api_ui_integration.md), [SRS §4.5](docs/SRS.md) |

---

## Tài liệu hướng dẫn chi tiết (SRS, Playbooks & ADR)

Mỗi thành viên bắt buộc đọc **SRS v1.0**, **Master Guide** và **ADR-0001** trước, sau đó làm theo đúng từng bước trong Playbook của mình:

| Thành viên | Tài liệu chi tiết | Nội dung chính |
| :--- | :--- | :--- |
| **Đặc tả yêu cầu (SRS)** | [SRS.md](docs/SRS.md) | Đặc tả chuẩn ISO/IEC/IEEE 29148: 27 FR, 21 NFR định lượng, Interface Contracts, RTM & Release Gates |
| **Từ điển 92 Features** | [FEATURE_DICTIONARY.md](docs/FEATURE_DICTIONARY.md) | Nguồn gốc, công thức, tỷ lệ phủ thực tế, lý do ML & hướng dẫn Ablation A→E cho 92 features |
| **Chung cả 5 TV** | [00_MASTER_GUIDE_AND_PRE_WAVE0.md](docs/playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) | Kiến trúc tổng thể, từ điển thuật ngữ, Contracts 7 bảng, WBS & Setup máy |
| **Kiến trúc đa nguồn** | [ADR-0001](docs/adr/0001-multi-source-ingestion-and-resolution.md) ([Index](docs/adr/README.md)) | Bronze `source_enrichment_raw`, `supports_as_of`, `reconcile_sources`, `FeatureBlock` Protocol |
| **TV1 (Tran Tien Dung) — Data Engineering** | [TV1_data_engineering.md](docs/playbooks/TV1_data_engineering.md) | IMDb TSV, DB 7 bảng, Wikidata `P345`/`P577`, Wikipedia `as-of t₀`, AKAs, On-demand |
| **TV2 (Ha Duc Duong) — Data Prep & Features** | [TV2_data_prep_features.md](docs/playbooks/TV2_data_prep_features.md) | Multi-source Resolution, Cleaners, Cast/Crew History `as-of t₀`, `FeatureTransformer` & `FeatureBlock` |
| **TV3 (Lang Hong Nguyet Anh) — EDA & Modeling** | [TV3_eda_modeling.md](docs/playbooks/TV3_eda_modeling.md) | EDA 2015–2025, Temporal Split, Baselines, LightGBM/CatBoost, Ablation & Optuna |
| **TV4 (Tran Sy Nguyen) — Eval, XAI & MLOps** | [TV4_eval_xai_mlops.md](docs/playbooks/TV4_eval_xai_mlops.md) | MLflow Registry, SHAP, Conformal Interval, Proxy Audit & Prospective Live Eval |
| **TV5 (Vu Nhat Minh Duong) — API, UI & Integration** | [TV5_api_ui_integration.md](docs/playbooks/TV5_api_ui_integration.md) | FastAPI (Mock + Real), Streamlit UI, Docker Compose, GitHub Actions CI |

---

## Quickstart (Chạy thử & Kiểm tra 3-Tier Pipeline Gate)

1. **Cài đặt dependencies:**
   ```bash
   cp .env.example .env
   uv sync
   ```
2. **Chạy 3-Tier Pipeline Gate (Linter + Format + Unit/Contracts/ML Invariants):**
   ```bash
   uv run ruff check .
   uv run ruff format --check src/movierating/preparation/ tests/ scripts/
   uv run pytest tests/ -v
   ```
   *(Lưu ý: 4 test của các module TV3/TV4 chưa triển khai được đánh dấu `@pytest.mark.xfail(strict=True, raises=NotImplementedError)` — tuyệt đối không dùng `@pytest.mark.skip`.)*
3. **Chạy thử Backend API & Web UI ở chế độ Mock (`USE_MOCK=true`):**
   ```bash
   # Terminal 1: FastAPI
   uv run uvicorn movierating.serving.api:app --reload --port 8000

   # Terminal 2: Streamlit UI
   uv run streamlit run ui/app.py
   ```
   Mở trình duyệt tại `http://localhost:8000/docs` (Swagger API) hoặc `http://localhost:8501` (Web UI).
