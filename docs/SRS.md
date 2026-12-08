# Software Requirements Specification (SRS)
## Movie Rating Prediction System — Pre-Release IMDb Rating Prediction (`as-of t₀`, 1-Config IMDb 33 Features)

| Trường thông tin | Chi tiết |
| :--- | :--- |
| **Mã tài liệu** | `SRS-MRS-2026-002` *(kế thừa `SRS-MRS-2026-001` lưu tại `expired/docs/SRS.md`)* |
| **Phiên bản** | `v2.0.0` *(Scope Lock: Single-Config IMDb 33 Features — Bỏ Ablation đa nguồn)* |
| **Chuẩn áp dụng** | ISO/IEC/IEEE 29148:2018 (kế thừa IEEE 830) + ISO/IEC 25010 + ML Systems Engineering |
| **Ngày cập nhật** | `2026-12-08` |
| **Quy mô** | Đồ án môn học tiệm cận Đồ án Tốt nghiệp (5 thành viên — End-to-End ML System) |
| **Mốc đồng bộ mã nguồn** | `main` (`4d8bfbd` — PR #8: Archive multi-source to `expired/`, clean IMDb 33-feature pipeline, `96 passed, 4 xfailed`) |
| **Trạng thái** | `Approved Baseline v2.0` (chính thức hóa TV1–TV2 & đặc tả WBS chi tiết cho toàn bộ TV1–TV5) |

> [!NOTE]
> **Lý do chuyển sang Baseline v2.0 (2026-12-08):** Để bảo đảm chất lượng sâu, đồng nhất 100% độ phủ trên toàn bộ **54,456 phim** và phù hợp quỹ thời gian thực tế của TV3–TV4, dự án chốt vận hành trên **duy nhất 1 cấu hình dữ liệu chuẩn (`imdb_processed.parquet` / `.csv` — 33 features IMDb sạch)** thay cho kế hoạch đa nguồn 92 cột + Ablation 4–5 config trước đó. Toàn bộ tài liệu, báo cáo, mã nguồn và test của phiên bản v1.0 đã được lưu giữ nguyên trạng tại [expired/README.md](../expired/README.md).

---

## 1. Giới thiệu (Introduction)

### 1.1 Mục đích (Purpose)
Tài liệu Đặc tả Yêu cầu Phần mềm (SRS v2.0) định nghĩa đầy đủ, định lượng và kiểm chứng được toàn bộ **22 Yêu cầu Chức năng (FR)**, **19 Yêu cầu Phi Chức năng (NFR)**, **Hợp đồng Giao diện Biên (Interface Contracts)** và **Ma trận Truy vết Yêu cầu (RTM)** cho hệ thống **Movie Rating Prediction System**. Tài liệu phục vụ 3 mục tiêu:
1. **Nhóm phát triển 5 thành viên (TV1–TV5):** Nguồn chân lý duy nhất để phân rã thành **WBS chi tiết** trong từng Playbook, làm rõ đầu vào/đầu ra bàn giao và tiêu chí nghiệm thu (Definition of Done).
2. **Quy trình kiểm thử & CI/CD:** Ánh xạ 1-1 xuống bộ kiểm thử 3 tầng (*3-Tier Pipeline Gate*: Unit, Contracts, ML Invariants & Behavioral Smoke).
3. **Hội đồng đánh giá / Giảng viên hướng dẫn:** Cung cấp chuẩn mực nghiệm thu minh bạch theo quy trình Kỹ nghệ Phần mềm & Kỹ nghệ Hệ thống Học máy (ML Systems Engineering).

### 1.2 Phạm vi hệ thống (Scope)

**Trong phạm vi (In-Scope — Single-Config IMDb 33 Features):**
- Thu thập hợp pháp và lưu trữ dữ liệu IMDb Non-Commercial Datasets (4 tệp `.tsv.gz`: `title.basics`, `title.ratings`, `title.principals`, `name.basics`) cho phim điện ảnh (`titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`), xuất đủ 16 trường chuẩn TV1 → TV2 ([TV1_TV2_IMDB_FIELDS.md](../data/sample/TV1_TV2_IMDB_FIELDS.md)).
- Tiền xử lý & Kỹ nghệ đặc trưng sạch `as-of t₀` (`FeatureTransformer` 1-config): làm sạch `runtime_minutes`, mã hóa 26 thể loại `genre_*`, tổng hợp 6 đặc trưng lịch sử đạo diễn & top-3 diễn viên `as-of t₀` (`min_num_votes = 100`), lọc cohort & chia **Temporal Split** rời rạc (`train <= 2023`, `val == 2024`, `test == 2025`, `prospective >= 2026`), kèm kiểm định định lượng ngưỡng `MIN_NUM_VOTES = 100` ([cohort_threshold_report.md](./reports/cohort_threshold_report.md)).
- Phân tích khám phá dữ liệu (EDA 2015–2025) trên bộ sạch 33 features, huấn luyện & so sánh có hệ thống 4 họ mô hình (`RandomForest`, `LightGBM`, `XGBoost`, `CatBoost`) + `GenreMeanBaseline`, và tối ưu siêu tham số bằng `Optuna` trên `Val 2024`.
- Kiểm định mô hình độc lập 1 lần duy nhất trên tập khóa `Test 2025`, giải thích cục bộ & toàn cục bằng **SHAP** (`TreeExplainer`), ước lượng khoảng tin cậy 80% bằng **Conformal Prediction (`MAPIE`)**, quản trị vòng đời mô hình trên **MLflow Registry** kèm **Model Promotion Gate**, phân tích sai số Top-20, phát hiện **Data Drift (KS-test)** và **Prospective Live Evaluation** trên phim mới `2026+`.
- Cung cấp REST API (**FastAPI**), giao diện Web 3 tab (**Streamlit**), đóng gói **Docker Compose** và kiểm định tự động **GitHub Actions CI**.

**Ngoài phạm vi (Out-of-Scope — Đã lưu trữ tại `expired/` hoặc nằm ngoài đồ án):**
- Không chạy Ablation Study nhiều cấu hình dữ liệu (Config A/B/C/D/E); không dùng Wikipedia/Wikidata/IMDb AKAs/TMDB/Plot Embeddings trong pipeline vận hành v2.0.
- Không dự đoán cho TV Series, tập phim truyền hình, trò chơi điện tử hoặc nội dung `isAdult = 1`.
- Không cào HTML trực tiếp từ trang web IMDb.
- Không sử dụng trường hậu phát hành (`num_votes`, `eval_num_votes`, `average_rating`, `target_rating`, `worldwide_gross`, `awards`, `num_*_reviews`) làm biến đầu vào `X`.
- Không triển khai AuthN/AuthZ, thanh toán, hay cụm Kubernetes đa vùng.

### 1.3 Thuật ngữ & Từ viết tắt (Definitions, Acronyms, Abbreviations)

| Thuật ngữ | Định nghĩa trong phạm vi dự án v2.0 |
| :--- | :--- |
| **`t₀` & `as-of t₀`** | Mốc thời gian dự đoán (`start_year` / `as_of_date`, hỗ trợ linh hoạt `T-7` cho Prospective Eval). Chỉ các phim có thời điểm phát hành nhỏ hơn nghiêm ngặt mốc này mới được tính vào lịch sử đạo diễn/diễn viên. |
| **`tconst` / `nconst`** | Mã định danh duy nhất của phim (`tt...`) và đạo diễn/diễn viên (`nm...`) trên IMDb. |
| **Cohort `>= 100 votes`** | Tập phim đạt tối thiểu `MIN_NUM_VOTES = 100` và `averageRating ∈ [1.0, 10.0]` (`54,456` phim từ tổng `126,036` phim có rating) nhằm loại bỏ nhãn nhiễu và bảo vệ `history_features`. |
| **Temporal Split** | Chia tập chặt theo năm phát hành: `Train (2015–2023)`, `Val (2024)`, `Test (2025)` khóa chặt, `Prospective (2026+)`. |
| **Train-Serving Skew** | Sai lệch về schema, kiểu dữ liệu, mặt nạ `NaN` hoặc giá trị số giữa biến đổi batch lúc huấn luyện và biến đổi đơn lẻ lúc suy luận trực tuyến. |
| **Conformal Prediction** | Phương pháp hiệu chỉnh sai số trên `Val 2024` (dùng `MAPIE`) để tạo khoảng tin cậy `[ci_lower, ci_upper]` có bảo chứng xác suất bao phủ `80%` (`alpha = 0.20`). |
| **SHAP** | *SHapley Additive exPlanations* — phân rã mức đóng góp cộng/trừ của từng đặc trưng trong 33 cột vào điểm dự đoán. |
| **Model Promotion Gate** | Cổng kiểm duyệt tự động chỉ gán alias `production` trên MLflow khi mô hình vượt `GenreMeanBaseline` tối thiểu `5%` về `Val 2024 MAE` và vượt qua kiểm tra anti-leakage. |
| **Prospective Evaluation** | Đánh giá xuôi theo thời gian thực: lưu dự đoán kèm timestamp cho `10–20` phim mới `2026+` trước khi đủ vote, sau 1–3 tuần đối chiếu với `rating_snapshots` thật. |

### 1.4 Tài liệu tham chiếu (References)
- [README.md](../README.md) — Tổng quan kiến trúc, phân công & cài đặt.
- [feature_description.md](./feature_description.md) — Từ điển chính thức 38 cột (5 metadata + 33 features IMDb sạch).
- [cohort_threshold_report.md](./reports/cohort_threshold_report.md) — Báo cáo TV2 chứng minh định lượng ngưỡng `MIN_NUM_VOTES = 100`.
- [TV1_TV2_IMDB_FIELDS.md](../data/sample/TV1_TV2_IMDB_FIELDS.md) — Đặc tả 16 trường chuẩn bàn giao TV1 → TV2.
- [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) và Bộ 5 Playbooks WBS: [TV1](./playbooks/TV1_data_engineering.md), [TV2](./playbooks/TV2_data_prep_features.md), [TV3](./playbooks/TV3_eda_modeling.md), [TV4](./playbooks/TV4_eval_xai_mlops.md), [TV5](./playbooks/TV5_api_ui_integration.md).
- Lưu trữ phiên bản kế hoạch v1.0 cũ: [expired/README.md](../expired/README.md).

---

## 2. Mô tả tổng quan hệ thống (Overall Description)

### 2.1 Kiến trúc tổng thể & Hai luồng vận hành (Batch Training vs. Online Serving)

```mermaid
flowchart LR
    subgraph EXT["Nguon du lieu chinh chu"]
        IMDB["IMDb Non-Commercial TSV (.tsv.gz)"]
    end

    subgraph S1["TV1: Data Engineering"]
        ING["imdb_tsv.py (4 files)"]
        OND["ondemand.py (DuckDB Lookup)"]
        SNAP["snapshot_job.py (Weekly)"]
        DB[("DuckDB / PostgreSQL")]
    end

    subgraph S2["TV2: Data Prep & 33 Features"]
        AUD["Cohort Threshold Audit (>=100)"]
        FT["FeatureTransformer (33 cols)"]
        GOLD[("imdb_processed.{parquet,csv} + PeopleHistoryIndex")]
    end

    subgraph S3["TV3: EDA & Modeling (1 Config)"]
        EDA["EDA 2015-2025 (4 PNGs)"]
        MOD["Baselines, 4 GBDT/RF Models, Optuna"]
    end

    subgraph S4["TV4: Eval, XAI & MLOps"]
        MET["metrics.py (Slices & Model Gate)"]
        MLF[("MLflow Tracking & Registry")]
        XAI["Conformal MAPIE + SHAP"]
        MON["Test 2025, Top-20 Errors, Drift, Live Eval"]
    end

    subgraph S5["TV5: Serving, UI & Ops"]
        API["FastAPI (/health, /predict, /history)"]
        UI["Streamlit Web UI (3 Tabs)"]
    end

    IMDB --> ING
    IMDB --> SNAP
    ING --> DB
    SNAP --> DB

    DB --> AUD
    DB --> FT
    FT --> GOLD

    GOLD --> EDA
    GOLD --> MOD
    MOD -->|"Log runs & artifacts"| MLF
    MOD -->|"Import shared metrics"| MET

    GOLD --> MET
    MLF --> MET
    MET -->|"Promote Production"| MLF
    MLF --> XAI
    DB -->|"predictions vs rating_snapshots"| MON

    UI --> API
    API --> OND
    DB --> OND
    OND --> FT
    FT --> XAI
    XAI --> API
    API -->|"Persist predictions"| DB
```

### 2.2 Nhóm người dùng & Phân vai 5 thành viên (Stakeholders & Team Roles)

| Nhóm / Thành viên | Vai trò kỹ thuật | Phạm vi sở hữu trong SRS v2.0 |
| :--- | :--- | :--- |
| **Người dùng cuối** | End User | Nhập `imdb_id` hoặc `title` + `release_year` + `as_of_date` (tùy chọn) trên Web UI để nhận điểm dự đoán, khoảng tin cậy 80%, Top-5 SHAP và theo dõi bảng đối chiếu phim thực tế. |
| **TV1 — Tran Tien Dung** | Data Engineer | Sở hữu `storage/` & `ingestion/` (`imdb_tsv.py`, `ondemand.py`, `snapshot_job.py`): DB chuẩn, nạp 4 tệp IMDb TSV (16 trường chuẩn), tra cứu phim on-demand từ DuckDB, snapshot rating hằng tuần Wave 3. |
| **TV2 — Ha Duc Duong** | ML Data & Feature Engineer | Sở hữu `preparation/` (`cleaners.py`, `cohort.py`, `history_features.py`, `transformer.py`): Cohort Threshold Audit (`>= 100`), FeatureTransformer 33 cột sạch, `imdb_processed.{parquet,csv}`, `PeopleHistoryIndex`, cổng chống leakage & skew. |
| **TV3 — Lang Hong Nguyet Anh** | Data Scientist / ML Modeler | Sở hữu `modeling/` (`eda.py`, `baselines.py`, `train.py`, `tune.py`): EDA 2015–2025 trên `imdb_processed`, Temporal Split, 3 Baselines, so sánh 4 họ mô hình trên **1 config 33 features**, Optuna tuning trên `Val 2024`, log runs & artifact lên MLflow. |
| **TV4 — Tran Sy Nguyen** | ML Evaluation, XAI & MLOps Engineer | Sở hữu `evaluation/` (`metrics.py`, `registry.py`, `conformal.py`, `xai.py`, `error_analysis.py`, `drift.py`, `prospective.py`): Single Source of Truth metrics + Slice Audit + Model Gate, MLflow Registry, Conformal 80%, SHAP cục bộ/toàn cục, Test 2025 độc lập, Drift & Prospective Live Eval. |
| **TV5 — Vu Nhat Minh Duong** | Backend, Frontend & Integration Engineer | Sở hữu `serving/`, `ui/app.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`: FastAPI (`MockPredictionService` + `RealPredictionService`), Streamlit UI 3 tab, Docker Compose 1 lệnh, vận hành CI 3 tầng. |

### 2.3 Môi trường vận hành (Operating Environment)
- **Ngôn ngữ & Quản lý gói:** Python `>= 3.12`, quản lý phụ thuộc xác định qua `uv` ([pyproject.toml](../pyproject.toml) + `uv.lock`).
- **Cơ sở dữ liệu:** DuckDB `>= 1.0` + Parquet (`DATABASE_URL=duckdb:///data/processed/movierating.duckdb` hoặc mặc định `data/movierating.duckdb`); hỗ trợ PostgreSQL nếu bật ở Docker Compose.
- **Thư viện lõi v2.0:** `pydantic>=2.7`, `httpx>=0.27`, `duckdb>=1.0`, `pandas>=2.2`, `numpy>=1.26`, `scikit-learn>=1.5`, `lightgbm>=4.3`, `xgboost>=2.1`, `catboost>=1.2`, `optuna>=3.6`, `shap>=0.45`, `mapie>=0.8`, `mlflow>=2.14`, `fastapi>=0.111`, `streamlit>=1.36`, `altair>=5.0`, `joblib>=1.4`.
- **Hạ tầng triển khai & CI:** Container Linux (`python:3.12-slim`) qua Docker Compose (`mlflow`, `api`, `ui`); CI chạy trên GitHub Actions `ubuntu-latest`.

### 2.4 Ràng buộc thiết kế & Pháp lý (Design & Implementation Constraints)
1. **Pháp lý nguồn dữ liệu:** Chỉ dùng IMDb Non-Commercial Datasets (`.tsv.gz`) phục vụ học thuật/phi thương mại; nghiêm cấm HTML scraping.
2. **Chống rò rỉ thời gian (`as-of t₀`):** Lịch sử đạo diễn/diễn viên chỉ tính trên các phim có `prev_start_year < current_start_year` và `num_votes >= 100`.
3. **Khóa kín tập `Test 2025`:** Không sử dụng `Test 2025` cho EDA lựa chọn biến, chọn thuật toán hay Optuna tuning; chỉ chấm đúng **1 lần duy nhất** ở bước nghiệm thu cuối.
4. **Đồng nhất đường dẫn đặc trưng:** Batch training và Online serving bắt buộc đi qua cùng một lớp `FeatureTransformer` (33 cột xác định).

---

## 3. Yêu cầu Giao diện Biên (External Interface Requirements)

### 3.1 Giao diện Người dùng (Web UI — TV5)
Ứng dụng Streamlit (`http://localhost:8501`) cung cấp 3 tab chức năng:
1. **Tab 1 — Predict New Movie:** Form nhập `imdb_id` hoặc `title`, `release_year`, `as_of_date` (tùy chọn); hiển thị điểm dự đoán `X.XX / 10`, khoảng tin cậy 80% `[lower, upper]`, `model_version`, `data_source`, `warnings` (vd đạo diễn mới/thiếu runtime), và biểu đồ thanh ngang Altair cho Top-5 `ShapFactor`.
2. **Tab 2 — Analytics (2015–2025):** Tự động hiển thị báo cáo TV2 (`cohort_threshold_audit.png`, `cohort_threshold_audit.csv`, `cohort_threshold_tradeoff.csv`), biểu đồ EDA TV3 (`docs/reports/eda_*.png`), bảng so sánh mô hình (`model_comparison.csv`) và Global SHAP TV4 (`shap_summary.png`).
3. **Tab 3 — Live Tracking:** Đọc `GET /predictions/history`, đối chiếu `y_hat` + `[ci_lower, ci_upper]` với `actual_rating` (khi đã có), tô màu trạng thái `Trong khoảng` / `Ngoài khoảng`.

### 3.2 Giao diện Lập trình Ứng dụng (REST API — TV5)

| Endpoint | Method | Input | Output (`200 OK`) | Mã lỗi chuẩn |
| :--- | :--- | :--- | :--- | :--- |
| `/health` | `GET` | Không | `{"status": "ok", "mode": "mock" \| "production"}` | — |
| `/predict` | `POST` | `PredictRequest` JSON (bắt buộc `imdb_id` hoặc `title`; tùy chọn `release_year`, `as_of_date`) | `PredictResponse` JSON (`imdb_id`, `title`, `as_of_date`, `predicted_rating ∈ [1, 10]`, `confidence_interval`, `top_factors`, `model_version`, `data_source`, `warnings`) | `422` (payload rỗng/sai), `404` (`MovieNotFoundError`), `503` (model/DB chưa sẵn sàng) |
| `/predictions/history` | `GET` | Query param `limit` (mặc định `50`, nguyên dương) | Danh sách JSON từ bảng `predictions` join `rating_snapshots` mới nhất (nếu có) | `422` (`limit` sai) |

### 3.3 Giao diện Dữ liệu & Lưu trữ (Data Contracts)
- **Raw DB Contract ([db.py](../src/movierating/storage/db.py)):** Các bảng hoạt động chính cho kế hoạch v2.0 gồm `movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `predictions` (giữ nguyên schema tương thích 7 bảng trong `db.py`).
- **TV1 → TV2 Handoff Contract ([TV1_TV2_IMDB_FIELDS.md](../data/sample/TV1_TV2_IMDB_FIELDS.md)):** 16 trường chuẩn IMDb (`tconst`, `titleType`, `primaryTitle`, `originalTitle`, `isAdult`, `startYear`, `runtimeMinutes`, `genres`, `averageRating`, `numVotes`, `nconst`, `ordering`, `category`, `primaryName`, `birthYear`, `primaryProfession`).
- **Gold Processed Dataset Contract ([feature_description.md](./feature_description.md) & `imdb_feature_schema.json`):**
  - File chuẩn: `data/processed/imdb_processed.parquet` (1.10 MB) & `data/processed/imdb_processed.csv` (5.85 MB) — **54,456 dòng × 38 cột**.
  - **5 cột Metadata:** `tconst` (`string`, unique), `release_year` (`int64`), `split` (`train|val|test|prospective`), `target_rating` (`float64 ∈ [1.0, 10.0]`), `eval_num_votes` (`int64 >= 100`).
  - **33 cột Feature `X`:** `runtime_minutes` (1) + `genre_Action..genre_Western` (26) + `director_prev_movies_count`, `director_prev_avg_rating`, `is_debut_director`, `cast_top3_prev_movies_sum`, `cast_top3_prev_avg_rating`, `is_debut_cast` (6).
- **Serving & Model Artifacts:** `models/people_history_latest.parquet`, `models/people_history_index.joblib`, `models/best_model.joblib`, MLflow Model Registry alias `production` + Conformal Calibrator + SHAP Explainer.

---

## 4. Yêu cầu Chức năng (Functional Requirements — 22 FRs)

> **MoSCoW:** `M` = Must Have, `S` = Should Have, `C` = Could Have.  
> **Trạng thái:** `Verified` (có mã nguồn + test/báo cáo xác nhận trên `main`), `In Progress` (đang triển khai/PR mở), `Planned` (chưa cài đặt — stub).

### 4.1 Phân hệ Thu thập & Lưu trữ Dữ liệu — Data Engineering (TV1 — 4 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-DE-01`** | `M` | Hệ thống **PHẢI** khởi tạo và quản lý lược đồ CSDL chuẩn hợp đồng ([db.py](../src/movierating/storage/db.py)) chứa đủ các bảng cốt lõi (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `predictions`), hỗ trợ cấu hình qua `DATABASE_URL`. | [test_db_contract.py](../tests/contracts/test_db_contract.py) xanh 100%. | `Verified` |
| **`FR-DE-02`** | `M` | Hệ thống **PHẢI** tải dạng streaming và nạp idempotent 4 tệp IMDb TSV (`title.basics`, `title.ratings`, `title.principals`, `name.basics`) qua [imdb_tsv.py](../src/movierating/ingestion/imdb_tsv.py), lọc `titleType='movie'`, `isAdult=0`, `startYear>=2015`, giữ 4 vai trò (`director`, `actor`, `actress`, `writer`), ghi append-only `rating_snapshots` và đảm bảo đủ 16 trường chuẩn bàn giao TV1 → TV2. | Nạp `236,029` phim raw (`126,036` phim có rating, `54,456` phim đạt `>= 100` votes); [test_determinism_idempotency.py](../tests/ml_invariants/test_determinism_idempotency.py) xác nhận idempotent `0` trùng lặp. | `Verified` |
| **`FR-DE-03`** | `M` | Hệ thống **PHẢI** cung cấp hàm `fetch_movie_ondemand(imdb_id, title, release_year, as_of_date)` ([ondemand.py](../src/movierating/ingestion/ondemand.py)) tra cứu metadata phim + danh sách `director_nconsts`/`cast_nconsts` trực tiếp từ DuckDB theo `imdb_id` hoặc `(title, release_year)` và ném `MovieNotFoundError` khi không tồn tại. | [test_ingestion_connectors.py](../tests/unit/test_ingestion_connectors.py) xanh 100%; sẵn sàng nối `RealPredictionService`. | `Verified` *(Unit)* / `Pending E2E` |
| **`FR-DE-04`** | `M` | Hệ thống **PHẢI** cung cấp tác vụ định kỳ `run_rating_snapshot_job()` ([snapshot_job.py](../src/movierating/ingestion/snapshot_job.py)) tải `title.ratings.tsv.gz` mới nhất và ghi thêm snapshot theo ngày hiện tại vào `rating_snapshots` cho mọi `tconst` đã xuất hiện trong bảng `predictions`. | Unit test `test_run_rating_snapshot_job_updates_only_predicted_movies` xanh; chạy định kỳ cùng TV4 ở Wave 3. | `Verified` *(Unit)* / `Planned` *(Live Run)* |

### 4.2 Phân hệ Tiền xử lý & Kỹ nghệ Đặc trưng — Data Preparation & Features (TV2 — 5 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-DP-01`** | `M` | Hệ thống **PHẢI** làm sạch và chuẩn hóa đặc trưng tĩnh IMDb ([cleaners.py](../src/movierating/preparation/cleaners.py), [transformer.py](../src/movierating/preparation/transformer.py)): giữ `runtime_minutes ∈ [30, 360]` (ngoài biên đưa về `NaN`) và mã hóa multi-hot cố định 26 thể loại chuẩn `genre_Action..genre_Western`. | [test_cleaners.py](../tests/unit/test_cleaners.py) & [test_dirty_edge_resilience.py](../tests/ml_invariants/test_dirty_edge_resilience.py) xanh 100%. | `Verified` |
| **`FR-DP-02`** | `M` | Hệ thống **PHẢI** tính 6 đặc trưng lịch sử nhân sự **nghiêm ngặt `as-of t₀`** ([history_features.py](../src/movierating/preparation/history_features.py)): `director_prev_movies_count`, `director_prev_avg_rating`, `is_debut_director`, `cast_top3_prev_movies_sum`, `cast_top3_prev_avg_rating`, `is_debut_cast` (chỉ tính phim có `prev_start_year < current_start_year` và `num_votes >= 100`), giữ nguyên `NaN` cho debut. | [test_history_and_cohort.py](../tests/unit/test_history_and_cohort.py) & [test_anti_leakage.py](../tests/ml_invariants/test_anti_leakage.py) xanh 100%. | `Verified` |
| **`FR-DP-03`** | `M` | Hệ thống **PHẢI** lọc cohort hợp lệ (`num_votes >= 100`, `averageRating ∈ [1.0, 10.0]`), gán Temporal Split rời rạc (`train <= 2023`, `val == 2024`, `test == 2025`, `prospective >= 2026`), đổi tên `average_rating -> target_rating`, `num_votes -> eval_num_votes`, và fail-closed khi phát hiện trùng `tconst`, thiếu `release_year` hoặc bất kỳ cột cấm nào trong `X` ([cohort.py](../src/movierating/preparation/cohort.py)). | [test_feature_table_contract.py](../tests/contracts/test_feature_table_contract.py) xanh 100% (`54,456` phim: `42,654` train / `5,056` val / `4,278` test / `2,468` prospective). | `Verified` |
| **`FR-DP-04`** | `M` | TV2 **PHẢI** cung cấp báo cáo kiểm định định lượng bảo vệ quyết định lọc ngưỡng `MIN_NUM_VOTES = 100` trên toàn bộ 126,036 phim có rating (Vote-Bin stability, Temporal Coverage trade-off `T ∈ {1..1000}`, và History Pollution check `min_num_votes=1` vs `100`). | Đã xuất đủ bộ bằng chứng: [cohort_threshold_report.md](./reports/cohort_threshold_report.md), [cohort_threshold_audit.png](./reports/cohort_threshold_audit.png), `cohort_threshold_audit.{csv,json}`, `cohort_threshold_tradeoff.csv`. | `Verified` |
| **`FR-DP-05`** | `M` | Hệ thống **PHẢI** đóng gói toàn bộ pipeline 33 cột vào `FeatureTransformer` ([transformer.py](../src/movierating/preparation/transformer.py)) dùng chung Batch & Single Serving (`fit_transform_batch`, `transform_single_movie`, `save_artifacts`, `load_artifacts`), xuất `imdb_processed.{parquet,csv}`, `imdb_feature_schema.json`, `imdb_data_funnel.json`, [feature_description.md](./feature_description.md) và chỉ mục RAM `PeopleHistoryIndex` (`people_history_index.joblib`, `people_history_latest.parquet`). | Rebuild CLI thành công (`54,456 × 33`); [test_train_serving_skew.py](../tests/ml_invariants/test_train_serving_skew.py) xác nhận batch vs single khớp `atol=1e-12` và tra cứu index `< 5 ms`. | `Verified` |

### 4.3 Phân hệ Phân tích Khám phá & Mô hình hóa — EDA & Modeling (TV3 — 4 FRs, 1 Config Duy Nhất)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-ML-01`** | `M` | Hệ thống **PHẢI** chạy pipeline EDA tự động ([eda.py](../src/movierating/modeling/eda.py)) trên bộ sạch `data/processed/imdb_processed.parquet` (54,456 phim × 33 features) và xuất tối thiểu 4 biểu đồ PNG chuẩn hóa vào `docs/reports/eda_*.png`: (1) phân bố `target_rating` theo lát cắt `eval_num_votes` (`100–999` vs `>= 1000`), (2) điểm TB theo các thể loại chính `genre_*`, (3) xu hướng điểm 2015–2025, (4) tương quan & phân bố các biến số hợp lệ tại `t₀` (`runtime_minutes`, `director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `is_debut_*`). *(Dẫn chiếu `cohort_threshold_report.md` của TV2 cho ngưỡng `< 100`.)* | Sinh đủ 4 tệp `docs/reports/eda_*.png` không lỗi, hiển thị trực tiếp được trên Tab 2 Streamlit. | `Planned` |
| **`FR-ML-02`** | `M` | Hệ thống **PHẢI** cài đặt `split_by_year()` ([train.py](../src/movierating/modeling/train.py)) và 3 Baseline chuẩn ([baselines.py](../src/movierating/modeling/baselines.py)) trên đúng 33 features: `GenreMeanBaseline`, `RandomForestBaseline` (bọc `SimpleImputer(strategy="median")` chỉ fit `train`), và `BasicLGBM` mặc định. | Gỡ `@pytest.mark.xfail` ở `test_temporal_split_strictly_ordered` và `test_lgbm_beats_mean_baseline_on_synthetic_data`; thêm unit tests cho `GenreMeanBaseline` & `RandomForestBaseline`. | `Planned` |
| **`FR-ML-03`** | `M` | Hệ thống **PHẢI** huấn luyện & so sánh công bằng 4 họ mô hình (`RandomForestRegressor`, `LGBMRegressor`, `XGBRegressor`, `CatBoostRegressor`) cùng `GenreMeanBaseline` trên **duy nhất 1 config 33 features (`imdb_processed`)** trên `Val 2024` (dùng `compute_regression_metrics()` từ TV4), log toàn bộ run lên MLflow và xuất `docs/reports/model_comparison.csv`. *(Không chạy Ablation đa config; hỗ trợ tùy chọn Wave 3 thử nghiệm `sample_weight = log1p(eval_num_votes)` ngoài `X`.)* | `model_comparison.csv` đầy đủ 5 dòng mô hình và đủ chỉ số (`val_mae`, `val_rmse`, `val_r2`, `within_0_5_pct`, `within_1_0_pct`, `train_time_s`); toàn bộ run hiển thị trên MLflow UI; khóa chặt `Test 2025`. | `Planned` |
| **`FR-ML-04`** | `M` | Hệ thống **PHẢI** tối ưu siêu tham số bằng `Optuna` (`>= 30` trials) cho họ mô hình tốt nhất ([tune.py](../src/movierating/modeling/tune.py)) **chỉ tối ưu trên `Val 2024`**, lưu rõ artifact bản `Train`-fitted (để TV4 hiệu chỉnh Conformal trên `Val 2024` không overfit) và `models/best_model.joblib`, log kèm params/metrics lên MLflow. | `tune.py` tái lập được theo `random_state=42`, `joblib.load()` khớp dự đoán `atol=1e-12`, vượt `GenreMeanBaseline` tối thiểu `5%` về `Val 2024 MAE`. | `Planned` |

### 4.4 Phân hệ Kiểm định Độc lập, Giải thích AI & MLOps — Eval, XAI & MLOps (TV4 — 5 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-EV-01`** | `M` | Hệ thống **PHẢI** cung cấp thư viện đánh giá thống nhất ([metrics.py](../src/movierating/evaluation/metrics.py)): `compute_regression_metrics()`, `should_promote_model(val_mae, baseline_mae, min_improvement=0.05)`, và `evaluate_by_slices()` trên các lát cắt thực có của bộ 33 features (`genre_*`, `is_debut_director`, `is_debut_cast`, `eval_num_votes` `100–999` vs `>= 1000`, `release_year`; đổi mặc định `votes_col="eval_num_votes"`). | Gỡ `xfail` và pass [test_metrics_and_gate.py](../tests/unit/test_metrics_and_gate.py) + bổ sung unit tests cho `evaluate_by_slices()`. **Ưu tiên số 1 để mở khóa TV3.** | `Planned` *(Priority 1)* |
| **`FR-EV-02`** | `M` | Hệ thống **PHẢI** quản trị thí nghiệm & vòng đời mô hình qua MLflow ([registry.py](../src/movierating/evaluation/registry.py)): `setup_mlflow()`, `log_model_run()`, và `promote_to_production()` thực thi Model Promotion Gate (chỉ gắn alias `production` khi `should_promote_model() == True` và pass anti-leakage). | Unit tests xác nhận từ chối promote khi cải thiện `< 5%`, chấp nhận khi `>= 5%`; TV5 load được model alias `production`. **Ưu tiên số 1 cùng `FR-EV-01`.** | `Planned` *(Priority 1)* |
| **`FR-EV-03`** | `M` | Hệ thống **PHẢI** xây dựng lượng hóa độ bất định bằng Conformal Prediction ([conformal.py](../src/movierating/evaluation/conformal.py)): `fit_conformal_regressor()` dùng `MAPIE` hiệu chỉnh trên `Val 2024` (từ model fit trên `Train <= 2023`, `alpha = 0.20` — độ bao phủ 80%), và `predict_with_interval()` trả `(y_hat, ci_lower, ci_upper)` kẹp trong `[1.0, 10.0]`. | Unit tests xác nhận `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; báo cáo Empirical Coverage trên `Test 2025` thỏa `NFR-ML-04`. | `Planned` |
| **`FR-EV-04`** | `M` | Hệ thống **PHẢI** cung cấp giải thích SHAP toàn cục và cục bộ ([xai.py](../src/movierating/evaluation/xai.py)): `build_explainer()` (`shap.TreeExplainer`), `explain_single(explainer, X_single_row, top_k=5)` trả Top-5 yếu tố thuộc 33 features khớp `ShapFactor` giảm dần theo `|shap_impact|`, và xuất `docs/reports/shap_summary.png` trên `Test 2025`. | Gỡ `xfail` và pass `test_shap_explain_single_matches_prediction` trong [test_behavioral_smoke.py](../tests/ml_invariants/test_behavioral_smoke.py); xuất `docs/reports/shap_summary.png`. | `Planned` |
| **`FR-EV-05`** | `M` | Hệ thống **PHẢI** thực thi: (1) chấm điểm độc lập **1 lần duy nhất** trên `Test 2025` + **Top-20 Error Analysis** ([error_analysis.py](../src/movierating/evaluation/error_analysis.py)), (2) **Data Drift Monitoring** ([drift.py](../src/movierating/evaluation/drift.py)) bằng `ks_2samp` trên 5 biến liên tục thực có (`runtime_minutes`, `director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `director_prev_movies_count`, `cast_top3_prev_movies_sum`), và (3) **Prospective Live Evaluation** ([prospective.py](../src/movierating/evaluation/prospective.py)) trên `10–20` phim mới `2026+` đối chiếu `predictions` với `rating_snapshots`. | Xuất đủ 4 báo cáo: `docs/reports/test_2025_evaluation.json`, `top20_errors_test2025.csv`, `drift_report.json`, `prospective_eval_2026.csv` + unit tests cho từng module. | `Planned` |

### 4.5 Phân hệ API, Giao diện Web & Tích hợp Hệ thống — Serving, UI & Ops (TV5 — 4 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-SV-01`** | `M` | Hệ thống **PHẢI** cung cấp REST API bằng FastAPI ([api.py](../src/movierating/serving/api.py)) triển khai chuẩn Prediction API Contract (`/health`, `POST /predict`, `GET /predictions/history`), kiểm định đầu vào Pydantic v2 (`422`), ánh xạ `MovieNotFoundError` sang `404` và không lộ stacktrace `500`. | [test_api_contracts.py](../tests/contracts/test_api_contracts.py) xanh 100% (gồm cả `404` theo `title` và `imdb_id`). | `Verified` |
| **`FR-SV-02`** | `M` | Hệ thống **PHẢI** hỗ trợ chuyển đổi linh hoạt `MockPredictionService` (`USE_MOCK=true`, đồng bộ 33 features & lưu history demo) và `RealPredictionService` (`USE_MOCK=false`) trong [service.py](../src/movierating/serving/service.py) thực hiện 5 chặng End-to-End: (1) `TV1.fetch_movie_ondemand` (DuckDB), (2) `TV2.FeatureTransformer.transform_single_movie` (33 cột + `warnings` khi debut/thiếu runtime), (3) `TV4` MLflow `Production` + `predict_with_interval`, (4) `TV4.explain_single` Top-5 SHAP, (5) lưu/đọc bảng `predictions` join `rating_snapshots`. | Integration test E2E chạy xanh trên 3 kịch bản demo (phim đạo diễn veteran, phim đạo diễn debut, phim không tồn tại `404`); ghi/đọc chính xác từ `predictions`. | `In Progress` *(Mock Done; Real Wave 2/3)* |
| **`FR-SV-03`** | `M` | Hệ thống **PHẢI** cung cấp giao diện Streamlit 3 tab ([ui/app.py](../ui/app.py)): Tab 1 *Predict New Movie* (form + CI 80% + Altair SHAP + JSON error guard + tương thích Streamlit 1.68 `width="stretch"`), Tab 2 *Analytics (2015–2025)* (hiển thị báo cáo TV2 `cohort_threshold_audit.*`, `eda_*.png`, `model_comparison.csv`, `shap_summary.png`), Tab 3 *Live Tracking* (đối chiếu `predictions` vs `actual_rating` tô màu trong/ngoài khoảng). | PR #6 (`feat/tv5-api-ui-integration`) xanh CI (`97 passed, 4 xfailed`); nối dữ liệu thật hoàn chỉnh ở Wave 2/3. | `In Progress` *(PR #6 Ready)* |
| **`FR-SV-04`** | `M` | Hệ thống **PHẢI** đóng gói các dịch vụ (`mlflow`, `api`, `ui`) qua [Dockerfile](../Dockerfile) & [docker-compose.yml](../docker-compose.yml) khởi chạy bằng 1 lệnh `docker compose up --build`, và duy trì [ci.yml](../.github/workflows/ci.yml) chạy 3-Tier Pipeline Gate tự động trên mọi PR vào `main`. | `docker compose up --build` khởi chạy không lỗi, `/health` trả `200`, UI gọi được API qua mạng nội bộ container; GitHub Actions CI xanh 100%. | `In Progress` *(CI Verified, Docker Wave 3)* |

---

## 5. Yêu cầu Phi Chức năng (Non-Functional Requirements — 19 NFRs)

### 5.1 Chất lượng Mô hình & Tính Nghiêm ngặt Khoa học ML

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-ML-01`** | **Hiệu năng dự đoán & Model Gate** | Mô hình `Production` trên bộ 33 features IMDb **PHẢI** giảm `Val 2024 MAE` tối thiểu **`>= 5.0%`** so với `GenreMeanBaseline` mà không sử dụng bất kỳ đặc trưng hậu phát hành nào. | TV3, TV4 | `model_comparison.csv`, `should_promote_model()`, `test_2025_evaluation.json` |
| **`NFR-ML-02`** | **Chống rò rỉ dữ liệu tuyệt đối** | **0** cột thuộc `FORBIDDEN_LEAKAGE_COLUMNS` hoặc `eval_num_votes` trong ma trận `X`; biến đổi nhãn năm `2025` gây sai khác đúng **`0.0`** lên đặc trưng lịch sử các năm trước; tập `Test 2025` chấm đúng **1 lần duy nhất**. | TV2, TV3, TV4 | `test_anti_leakage.py`, `test_feature_table_contract.py` |
| **`NFR-ML-03`** | **Quản trị độ ổn định nhãn (`>= 100`)** | Ngưỡng `MIN_NUM_VOTES = 100` áp dụng nhất quán ở cả lọc cohort và `history_features`, kèm bằng chứng định lượng chứng minh điểm gãy phân phối nhãn và chặn ô nhiễm lịch sử đạo diễn. | TV2 | `docs/reports/cohort_threshold_report.md`, `cohort_threshold_audit.json` |
| **`NFR-ML-04`** | **Độ chuẩn xác Conformal (80%)** | 100% dự đoán thỏa `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`. Trên `Test 2025`, Empirical Coverage cho mục tiêu `80%` (`alpha = 0.20`) đạt trong khoảng **`[75.0%, 85.0%]`** với độ rộng hợp lý. | TV4 | `conformal.py` unit tests + `test_2025_evaluation.json` |
| **`NFR-ML-05`** | **Tính cộng tính toán học SHAP** | `|expected_value + sum(all_shap_values) - model.predict(row)| <= 1e-3`, và `explain_single()` trả về đúng `top_k` yếu tố sắp xếp giảm dần theo `|shap_impact|`. | TV4 | `test_shap_explain_single_matches_prediction` |
| **`NFR-ML-06`** | **Train-Serving Skew Parity** | Mặt nạ `NaN`, thứ tự 33 cột và `dtype` giữa batch và single inference khớp **100%** với sai số số học tối đa **`max |ΔX| < 1e-12`**. | TV2, TV5 | `tests/ml_invariants/test_train_serving_skew.py` |
| **`NFR-ML-07`** | **Minh bạch theo Lát cắt (Slice Fairness)** | Mọi báo cáo đánh giá cuối cùng bắt buộc tách bạch sai số theo tối thiểu 3 cặp lát cắt: `eval_num_votes` (`100–999` vs `>= 1000`), `is_debut_director` (`1` vs `0`), `is_debut_cast` (`1` vs `0`) cùng các thể loại `genre_*` lớn. | TV4 | `evaluate_by_slices()` + `test_2025_evaluation.json` |

### 5.2 Hiệu năng & Độ trễ

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-PF-01`** | **Độ trễ suy luận trực tuyến** | `POST /predict` hoàn tất end-to-end trong **`<= 500 ms` (p95)**; riêng `transform_single_movie()` đạt **`< 60 ms`** (ngưỡng smoke `< 200 ms`) và `PeopleHistoryIndex.lookup()` đạt **`< 5 ms`** trên 50k credits. | TV2, TV5 | `[SMOKE-03]` & `test_train_serving_skew.py` + log API |
| **`NFR-PF-02`** | **Thông lượng Batch Rebuild** | Biến đổi batch `500` phim hoàn tất trong **`< 3.0 s`**; rebuild toàn bộ `54,456` phim (`imdb_processed.{parquet,csv}` + `people_history_index.joblib`) hoàn tất trong **`< 30 s`** trên CPU. | TV2 | `[SMOKE-03]` & CLI `movierating.preparation.transformer` |
| **`NFR-PF-03`** | **Tài nguyên RAM & Startup Caching** | FastAPI nạp sẵn MLflow model, Conformal calibrator, SHAP explainer và `PeopleHistoryIndex` **1 lần duy nhất khi khởi động** (không đọc ổ đĩa theo từng request). Tổng RAM cụm Docker Compose vận hành ổn định trong **`<= 2 GB`**. | TV5, TV2, TV4 | `docker stats` & log startup FastAPI |

### 5.3 Độ tin cậy, Chịu lỗi & Toàn vẹn Dữ liệu

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-RL-01`** | **Idempotency khi nạp dữ liệu** | Chạy lặp lại `ingest_imdb_to_db()` hoặc `run_rating_snapshot_job()` trên cùng ngày tạo **0 bản ghi trùng lặp**. | TV1 | `test_determinism_idempotency.py`, `test_ingestion_connectors.py` |
| **`NFR-RL-02`** | **Xử lý lỗi & Suy giảm duyên dáng** | Không trả `HTTP 500` trần; API trả rõ `404`/`422`/`503`; UI xử lý an toàn lỗi kết nối & JSON hỏng; khi phim là đạo diễn/diễn viên debut hoặc thiếu `runtime_minutes`, hệ thống vẫn dự đoán hợp lệ kèm cảnh báo trong `PredictResponse.warnings`. | TV5, TV2 | `test_api_contracts.py`, kiểm thử giao diện `ui/app.py` |
| **`NFR-RL-03`** | **Chống chịu dữ liệu bẩn** | Ma trận `X` chứa **0 giá trị `+Inf/-Inf`**; không crash trước `runtime` âm/cực đại, thể loại lạ, hoặc bản ghi thiếu 100% credits/runtime. | TV2 | `tests/ml_invariants/test_dirty_edge_resilience.py` |
| **`NFR-RL-04`** | **Tính tái lập (Reproducibility)** | Cố định `random_state = 42` trên toàn bộ pipeline huấn luyện & Optuna; đầu ra batch bất biến theo thứ tự dòng đầu vào; lưu/nạp `joblib` khớp `atol = 1e-12`. | TV2, TV3, TV4 | `test_determinism_idempotency.py`, `[SMOKE-01]` |

### 5.4 Bảo trì, Bảo mật, Di động & Quan sát

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-MT-01`** | **Chuẩn mã nguồn & Độ phức tạp** | `uv run ruff check src tests ui` và `ruff format --check` đạt **0 lỗi**; chỉ số phức tạp McCabe **`C901 <= 10`** (loại trừ thư mục lưu trữ `expired/`). | Cả 5 TV | CI Gate 1 |
| **`NFR-MT-02`** | **Cổng Kiểm định 3 tầng (CI Gate)** | 100% PR vào `main` phải pass 3 tầng CI (Lint $\rightarrow$ Unit & Contracts $\rightarrow$ ML Invariants & Smoke). Cấm `@pytest.mark.skip`; trước khi đóng Wave 3 số test `xfail` phải về **`0`**. | Cả 5 TV (TV5 vận hành CI) | `.github/workflows/ci.yml` |
| **`NFR-SC-01`** | **Bảo mật & Truy vấn an toàn** | 0 secret/token lưu cứng trong mã nguồn; nạp cấu hình qua `.env` + `pydantic-settings`; 100% input HTTP qua Pydantic v2; 100% truy vấn DB dùng parameterized query (`?`). | Cả 5 TV | Code review PR + `.gitignore` |
| **`NFR-PO-01`** | **Triển khai đa nền tảng 1 lệnh** | Chạy đồng nhất trên Windows/macOS/Linux qua `uv sync` và `docker compose up --build`, không dùng đường dẫn tuyệt đối cục bộ. | TV5 | Kiểm chứng chéo trên máy >= 2 thành viên |
| **`NFR-OB-01`** | **Truy vết & Nhật ký vận hành** | Mọi dự đoán trực tuyến lưu đủ metadata vào bảng `predictions`; API ghi log độ trễ từng chặng (`fetch_ms`, `transform_ms`, `infer_shap_ms`); mọi lần train được log đầy đủ trên MLflow. | TV4, TV5 | Truy vấn bảng `predictions` + MLflow UI + API logs |

---

## 6. Ma trận Truy vết Yêu cầu & Cân bằng Phân công 5 Thành viên (RTM)

| Thành viên | Yêu cầu Chức năng (FR) | NFR chủ trì chính | Thư mục / File sở hữu | Cổng Kiểm chứng | Tiến độ (`2026-12-08`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Data Eng)* | `FR-DE-01` .. `FR-DE-04` (4 FRs) | `NFR-RL-01`, `NFR-SC-01`, `NFR-MT-01` | `storage/db.py`, `ingestion/{imdb_tsv,ondemand,snapshot_job}.py` | `test_db_contract.py`, `test_ingestion_connectors.py`, `test_determinism_idempotency.py` | **~90% Verified** *(còn chạy live `snapshot_job` Wave 3)* |
| **TV2** *(Data Prep & 33 Features)* | `FR-DP-01` .. `FR-DP-05` (5 FRs) | `NFR-ML-02`, `NFR-ML-03`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-02`, `NFR-RL-03`, `NFR-RL-04` | `preparation/{cleaners,cohort,history_features,transformer}.py`, `docs/feature_description.md`, `docs/reports/cohort_threshold_*` | `test_cleaners.py`, `test_history_and_cohort.py`, `test_feature_table_contract.py`, `tests/ml_invariants/*` | **100% Verified (5/5 FRs)** *(54,456 × 33 features sạch + báo cáo ngưỡng 100)* |
| **TV3** *(EDA & Modeling — 1 Config)* | `FR-ML-01` .. `FR-ML-04` (4 FRs) | `NFR-ML-01`, `NFR-ML-02`, `NFR-RL-04`, `NFR-MT-01`, `NFR-MT-02` | `modeling/{eda,baselines,train,tune}.py` | `test_behavioral_smoke.py` + unit tests mới, `eda_*.png`, `model_comparison.csv`, `models/best_model.joblib` | **Sẵn sàng chạy ngay** *(dữ liệu `imdb_processed` đã bàn giao)* |
| **TV4** *(Eval, XAI & MLOps)* | `FR-EV-01` .. `FR-EV-05` (5 FRs) | `NFR-ML-01`, `NFR-ML-02`, `NFR-ML-04`, `NFR-ML-05`, `NFR-ML-07`, `NFR-OB-01` | `evaluation/{metrics,registry,conformal,xai,error_analysis,drift,prospective}.py` | `test_metrics_and_gate.py`, `test_behavioral_smoke.py` + unit tests MAPIE/Registry/Drift/Prospective | **Ưu tiên mở PR Wave 1** *(`metrics.py` + `registry.py` để unblock TV3)* |
| **TV5** *(API, UI & Ops)* | `FR-SV-01` .. `FR-SV-04` (4 FRs) | `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-03`, `NFR-RL-02`, `NFR-MT-02`, `NFR-SC-01`, `NFR-PO-01`, `NFR-OB-01` | `serving/{api,service}.py`, `ui/app.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `test_api_contracts.py`, E2E test, `docker compose up --build`, GitHub Actions CI | **~55% hoàn thành** *(API + CI + PR #6 UI Wave 1 sẵn sàng merge; chờ TV3/TV4 để nối `RealPredictionService`)* |

---

## 7. Kế hoạch Nghiệm thu theo 3 Cổng Phát hành (Release Gates)

1. **Gate 2A — Unblock Modeling & Governance (TV4 $\rightarrow$ TV3):**
   - TV4 hoàn thiện `FR-EV-01` (`metrics.py` với `votes_col="eval_num_votes"`) + `FR-EV-02` (`registry.py`) và gỡ `xfail` ở `test_metrics_and_gate.py`.
   - TV3 hoàn thiện `FR-ML-01` (4 biểu đồ `eda_*.png`) + `FR-ML-02` (`split_by_year` & 3 Baselines) và gỡ `xfail` liên quan.
2. **Gate 2B — Model Freeze, XAI & Conformal Sign-off (TV3 $\rightarrow$ TV4 $\rightarrow$ TV5):**
   - TV3 hoàn thiện `FR-ML-03..04` (`model_comparison.csv` 4 họ mô hình trên 33 features, Optuna tuning trên `Val 2024`, log artifact `Train`-fitted + `models/best_model.joblib` lên MLflow).
   - TV4 hoàn thiện `FR-EV-03..05` (Conformal 80% thỏa `NFR-ML-04`, SHAP thỏa `NFR-ML-05` + `shap_summary.png`, Model Gate gắn alias `production`, chấm khóa `Test 2025` đúng 1 lần + Top-20 Error Analysis + KS-test Drift).
   - **Điều kiện qua Gate 2B:** **`0`** test `xfail` còn sót trong toàn bộ repo; CI xanh 100%; `ruff check = 0`.
3. **Gate 3 — End-to-End Production, Docker & Prospective Live Eval (TV5 + TV4 + TV1):**
   - TV5 hoàn thiện `RealPredictionService`, nối UI 3 tab với API thật và chạy thông `docker compose up --build` (`FR-SV-02..04`).
   - TV1 chạy `snapshot_job.py` định kỳ; TV4 xuất báo cáo **Prospective Live Evaluation** trên `10–20` phim mới `2026+` (`prospective_eval_2026.csv`).
   - Diễn tập thành công 3 kịch bản Demo trực tiếp: phim đạo diễn veteran (`< 0.5 s`), phim đạo diễn debut có cảnh báo `warnings` + khoảng tin cậy rộng hơn, và phim không tồn tại trả `404` thân thiện.
