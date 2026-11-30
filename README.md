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

Nhìn vào cây thư mục dưới đây, mỗi thành viên biết chính xác file code, file test và tài liệu hướng dẫn thuộc trách nhiệm của mình:

```text
movie-rating-system/
├─ pyproject.toml                    # Cấu hình dependencies, ruff, pytest (chung)
├─ .env.example                      # Mẫu biến môi trường (chung)
├─ Dockerfile                        # Đóng gói container (TV5)
├─ docker-compose.yml                # Khởi chạy api + ui + mlflow (TV5)
├─ .github/workflows/ci.yml          # CI chạy ruff + pytest tự động (TV5)
├─ data/
│  ├─ raw/                           # Dữ liệu thô IMDb TSV / Parquet (TV1)
│  ├─ sample/                        # sample_1000.parquet để dev & test nhanh (TV1)
│  └─ processed/                     # feature_table.parquet đã lọc leakage (TV2)
├─ models/                           # Model artifacts cục bộ (TV3 / TV4)
├─ docs/
│  ├─ reports/                       # Biểu đồ EDA, SHAP, bảng đánh giá (TV3 / TV4)
│  └─ playbooks/                     # Bộ tài liệu hướng dẫn chi tiết cho 5 thành viên
├─ src/movierating/
│  ├─ config.py                      # Hằng số chung & Draft Contracts v0.1 (TV1 / Chung)
│  ├─ schemas.py                     # Pydantic schemas cho Raw & API Contract (Chung)
│  ├─ storage/                       # DB schema & connection helper (TV1)
│  ├─ ingestion/                     # IMDb TSV, Wikidata, Wiki revisions, On-demand (TV1)
│  ├─ preparation/                   # Matching, cleaners, history as-of t0, transformer (TV2)
│  ├─ modeling/                      # EDA, Baselines, Train, Ablation, Optuna (TV3)
│  ├─ evaluation/                    # MLflow, Metrics, Conformal, SHAP, Drift, Live (TV4)
│  └─ serving/                       # FastAPI endpoints & Mock/Real service (TV5)
├─ ui/
│  └─ app.py                         # Giao diện Streamlit 3 tab (TV5)
└─ tests/
   ├─ test_contracts.py              # Test config & Pydantic contracts (chạy ngay Day 0)
   ├─ test_ingestion.py              # TDD suite cho TV1
   ├─ test_features.py               # TDD suite & Anti-Leakage test cho TV2
   ├─ test_modeling.py               # TDD suite cho TV3
   ├─ test_evaluation_xai.py         # TDD suite cho TV4
   └─ test_api.py                    # TDD suite cho TV5 (chạy ngay với USE_MOCK=true)
```

---

## Tài liệu hướng dẫn chi tiết (Playbooks)

Mỗi thành viên bắt buộc đọc **Master Guide** trước, sau đó làm theo đúng từng bước trong Playbook của mình:

| Thành viên | Playbook chi tiết | Nội dung chính |
| :--- | :--- | :--- |
| **Chung cả 5 TV** | [00_MASTER_GUIDE_AND_PRE_WAVE0.md](docs/playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) | Kiến trúc tổng thể, từ điển thuật ngữ, Draft Contracts v0.1 & Setup máy |
| **TV1 (Tran Tien Dung) — Data Engineering** | [TV1_data_engineering.md](docs/playbooks/TV1_data_engineering.md) | IMDb TSV, DB schema, Wikidata `P345`, Wikipedia Revisions `as-of t₀`, On-demand |
| **TV2 (Ha Duc Duong) — Data Prep & Features** | [TV2_data_prep_features.md](docs/playbooks/TV2_data_prep_features.md) | Entity Matching 2 tầng, Cleaners, Cast/Crew History `as-of t₀`, Anti-Leakage |
| **TV3 (Lang Hong Nguyet Anh) — EDA & Modeling** | [TV3_eda_modeling.md](docs/playbooks/TV3_eda_modeling.md) | EDA 2015–2025, Temporal Split, Baselines, LightGBM/CatBoost, Optuna |
| **TV4 (Tran Sy Nguyen) — Eval, XAI & MLOps** | [TV4_eval_xai_mlops.md](docs/playbooks/TV4_eval_xai_mlops.md) | MLflow Registry, SHAP, Conformal Prediction, Prospective Live Eval |
| **TV5 (Vu Nhat Minh Duong) — API, UI & Integration** | [TV5_api_ui_integration.md](docs/playbooks/TV5_api_ui_integration.md) | FastAPI (Mock + Real), Streamlit UI, Docker Compose, GitHub Actions CI |

---

## Quickstart (Chạy thử ngay từ Day 0)

1. **Cài đặt dependencies:**
   ```bash
   cp .env.example .env
   uv sync
   ```
2. **Kiểm tra linter & test khung:**
   ```bash
   uv run ruff check .
   uv run pytest -v
   ```
3. **Chạy thử Backend API & Web UI ở chế độ Mock (`USE_MOCK=true`):**
   ```bash
   # Terminal 1: FastAPI
   uv run uvicorn movierating.serving.api:app --reload --port 8000

   # Terminal 2: Streamlit UI
   uv run streamlit run ui/app.py
   ```
   Mở trình duyệt tại `http://localhost:8000/docs` (Swagger API) hoặc `http://localhost:8501` (Web UI).
