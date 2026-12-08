# Software Requirements Specification (SRS)
## Movie Rating Prediction System — Pre-Release IMDb Rating Prediction (`as-of t₀`, Frozen Jina v5 Nano × TabM)

| Trường thông tin | Chi tiết |
| :--- | :--- |
| **Mã tài liệu** | `SRS-MRS-2026-003` *(kế thừa `v1.0` tại `expired/docs/SRS.md` và `v2.0` tại `expired/docs_v2/SRS.md`)* |
| **Phiên bản** | `v3.0.0` *(Scope Lock: IMDb 38 Tabular + 2 Raw Text Features · Frozen Jina v5 Nano × TabM)* |
| **Chuẩn áp dụng** | ISO/IEC/IEEE 29148:2018 (kế thừa IEEE 830) + ISO/IEC 25010 + ML Systems Engineering |
| **Ngày cập nhật** | `2026-12-09` |
| **Quy mô** | Đồ án môn học tiệm cận Đồ án Tốt nghiệp (5 thành viên — End-to-End ML System) |
| **Mốc đồng bộ mã nguồn** | TV1–TV3 hoàn tất & đồng bộ bit-for-bit (`0` sai lệch trên `54,456 × 40` cột so với notebook TV3), `IMDbRatingPredictorAdapter` & UI tiếng Anh sẵn sàng, **`111 passed, 1 xfailed`** |
| **Trạng thái** | `Approved Baseline v3.0` (chính thức hóa TV1–TV3 & checklist bàn giao TV4–TV5 tại [HANDOVER_CHECKLIST_TV4_TV5.md](./HANDOVER_CHECKLIST_TV4_TV5.md)) |

> [!NOTE]
> **Lịch sử tiến hóa Baseline (`v1.0 → v2.0 → v3.0`):**
> - **v1.0 (lưu tại `expired/docs/`):** Đa nguồn Wikipedia/Wikidata/IMDb AKAs/TMDB (92 cột + Ablation 4 config).
> - **v2.0 (lưu tại `expired/docs_v2/`):** 1 cấu hình IMDb thuần bảng 33 cột (bỏ toàn bộ trường string & `people_raw.birthYear`) + 4 họ GBDT/RF + Optuna.
> - **v3.0 (hiện hành — `2026-12-09`):** Giữ 100% nguồn IMDb Non-Commercial chính thức (4 tệp `.tsv.gz`, 16 trường chuẩn), **khai thác trọn vẹn cả 16 trường** bằng **38 đặc trưng bảng** (33 lõi + 5 tuổi nhân sự `AGE_COLUMNS`) + **2 cột raw text** (`primary_title`, `movie_text`) đồng bộ tuyệt đối với mô hình **Frozen Jina v5 Nano × TabM (ICLR 2025)** (`E01_TabM` 35 chiều & `E02_Jina_TabM` 291 chiều). Toàn bộ tài liệu/mã nguồn các bản cũ được lưu nguyên trạng tại [expired/README.md](../expired/README.md).

---

## 1. Giới thiệu (Introduction)

### 1.1 Mục đích (Purpose)
Tài liệu Đặc tả Yêu cầu Phần mềm (SRS v3.0) định nghĩa đầy đủ, định lượng và kiểm chứng được toàn bộ **22 Yêu cầu Chức năng (FR)**, **19 Yêu cầu Phi Chức năng (NFR)**, **Hợp đồng Giao diện Biên (Interface Contracts)** và **Ma trận Truy vết Yêu cầu (RTM)** cho hệ thống **Movie Rating Prediction System**. Tài liệu phục vụ 3 mục tiêu:
1. **Nhóm phát triển 5 thành viên (TV1–TV5):** Nguồn chân lý duy nhất để phân rã thành **WBS chi tiết** trong từng Playbook và [HANDOVER_CHECKLIST_TV4_TV5.md](./HANDOVER_CHECKLIST_TV4_TV5.md).
2. **Quy trình kiểm thử & CI/CD:** Ánh xạ 1-1 xuống bộ kiểm thử 3 tầng (*3-Tier Pipeline Gate*: Unit, Contracts, ML Invariants & Behavioral Smoke).
3. **Hội đồng đánh giá / Giảng viên hướng dẫn:** Cung cấp chuẩn mực nghiệm thu minh bạch theo quy trình Kỹ nghệ Phần mềm & Kỹ nghệ Hệ thống Học máy (ML Systems Engineering).

### 1.2 Phạm vi hệ thống (Scope)

**Trong phạm vi (In-Scope — IMDb 38 Tabular + 2 Text · Jina v5 Nano × TabM):**
- Thu thập hợp pháp và lưu trữ dữ liệu IMDb Non-Commercial Datasets (4 tệp `.tsv.gz`: `title.basics`, `title.ratings`, `title.principals`, `name.basics`) cho phim điện ảnh (`titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`), bảo toàn đủ 16 trường chuẩn TV1 → TV2 ([TV1_TV2_IMDB_FIELDS.md](../data/sample/TV1_TV2_IMDB_FIELDS.md)).
- Tiền xử lý & Kỹ nghệ đặc trưng sạch `as-of t₀` ([transformer.py](../src/movierating/preparation/transformer.py)):
  - **38 đặc trưng bảng:** `runtime_minutes` `[30, 360]` (1), `genre_Action..genre_Western` (26), 6 lịch sử đạo diễn rank-1 & top-3 diễn viên `as-of t₀` (`min_num_votes = 100`, cast tính **trung bình có trọng số** `sum(prev_sum) / sum(prev_n)`), và 5 tuổi nhân sự `AGE_COLUMNS` trong `[0, 110]` (`director_age`, `writer_age`, `cast_top3_avg_age`, `cast_top3_min_age`, `cast_top3_max_age`).
  - **2 cột raw text:** `primary_title` và `movie_text` (ghép có cấu trúc từ `primaryTitle`, `originalTitle`, `genres`, `director_text`, `writer_text`, `cast_text` với fallback `'Unknown'`; TV2 **không bỏ string và không tự chạy embedding**).
  - Lọc cohort `>= 100` votes + chia **Temporal Split** rời rạc (`train <= 2023`, `val == 2024`, `test == 2025`, `prospective >= 2026`), kèm báo cáo kiểm định định lượng ngưỡng `MIN_NUM_VOTES = 100` ([cohort_threshold_report.md](./reports/cohort_threshold_report.md)).
- Phân tích khám phá dữ liệu (EDA chỉ trên `train`), tiền xử lý cấp mô hình (`38 → 32` cột EDA + `3` missing indicators = `35` cột tabular, median impute + z-score fit trên `train`), nhúng văn bản bằng **frozen `jinaai/jina-embeddings-v5-text-nano-text-matching`** (256 chiều, L2-normalized, `max_length = 192`), và huấn luyện 2 thực nghiệm đối chứng **TabM (ICLR 2025)**: `E01_TabM` (35 chiều) và `E02_Jina_TabM` (291 chiều, `< 1M` tham số trainable) so với `ConstantMedianBaseline` & `GenreMeanBaseline`.
- Kiểm định độc lập 1 lần duy nhất trên tập khóa `Test 2025`, giải thích cục bộ & toàn cục (local occlusion / attribution + SHAP), ước lượng khoảng tin cậy 80% bằng **Split Conformal Prediction** (`conformal_calibration.json`), quản trị vòng đời mô hình trên **MLflow Registry** kèm **Model Promotion Gate**, phân tích sai số Top-20, phát hiện **Data Drift (KS-test trên 10 biến liên tục)** và **Prospective Live Evaluation** trên phim mới `2026+`.
- Cung cấp REST API (**FastAPI** với `IMDbRatingPredictorAdapter`), giao diện Web 3 tab tiếng Anh (**Streamlit**), đóng gói **Docker Compose** và kiểm định tự động **GitHub Actions CI**.

**Ngoài phạm vi (Out-of-Scope — Đã lưu trữ tại `expired/` hoặc nằm ngoài đồ án):**
- Không dùng Wikipedia/Wikidata/IMDb AKAs/TMDB/Plot Summaries/Reviews/API trả phí; không chạy Ablation đa nguồn (lưu tại `expired/docs/`).
- Không chạy Optuna tuning hàng loạt hay fine-tune text encoder Jina (lưu các stub cũ tại `expired/docs_v2/` & `expired/src/movierating/modeling/`).
- Không dự đoán cho TV Series, tập phim truyền hình, trò chơi điện tử hoặc nội dung `isAdult = 1`.
- Không sử dụng trường hậu phát hành (`num_votes`, `eval_num_votes`, `average_rating`, `target_rating`, `worldwide_gross`, `awards`, `num_*_reviews`) làm biến đầu vào `X`.
- Không triển khai AuthN/AuthZ, thanh toán, hay cụm Kubernetes đa vùng.

### 1.3 Thuật ngữ & Từ viết tắt (Definitions, Acronyms, Abbreviations)

| Thuật ngữ | Định nghĩa trong phạm vi dự án v3.0 |
| :--- | :--- |
| **`t₀` & `as-of t₀`** | Mốc thời gian dự đoán (`release_year` / `as_of_date`, hỗ trợ `T-7` cho Prospective Eval). Chỉ các phim có năm phát hành `< current_release_year` và `numVotes >= 100` mới được tính vào lịch sử nhân sự. |
| **`tconst` / `nconst`** | Mã định danh duy nhất của phim (`tt...`) và nhân sự (`nm...`) trên IMDb. |
| **Cohort `>= 100 votes`** | Tập phim đạt `MIN_NUM_VOTES = 100` và `averageRating ∈ [1.0, 10.0]` (`54,456` phim từ tổng `126,036` phim có rating) nhằm loại bỏ nhãn nhiễu và chống ô nhiễm `history_features`. |
| **Temporal Split** | Chia tập chặt theo năm phát hành: `Train (2015–2023)`, `Val (2024)`, `Test (2025)` khóa chặt, `Prospective (2026+)`. |
| **`movie_text`** | Chuỗi văn bản có cấu trúc ghép từ 6 trường IMDb (`Title`, `Original title`, `Genres`, `Director`, `Writer`, `Cast`) để cấp vào frozen Jina v5 Nano ở bước suy luận `E02_Jina_TabM`. |
| **`TabM` & `Jina v5 Nano`** | Kiến trúc mạng bảng BatchEnsemble (`tabm==0.0.3`, `< 1M` params) kết hợp bộ mã hóa văn bản đóng băng `jinaai/jina-embeddings-v5-text-nano-text-matching` (256d Matryoshka). |
| **Train-Serving Skew** | Sai lệch về schema, kiểu dữ liệu, công thức lịch sử/tuổi hoặc chuỗi `movie_text` giữa huấn luyện và suy luận trực tuyến (đã kiểm chứng **`0` sai lệch** trên toàn bộ `54,456 × 40` cột). |
| **Split Conformal Prediction** | Hiệu chỉnh phân vị phần dư `|y_val - y_hat_val|` trên `Val 2024` ($\alpha = 0.20$) xuất `conformal_calibration.json` tạo khoảng `[ci_lower, ci_upper]` bảo chứng bao phủ `80%`. |
| **Model Promotion Gate** | Cổng kiểm duyệt tự động chỉ gán alias `production` trên MLflow khi mô hình vượt baseline tối thiểu `5%` về `Val 2024 MAE` và sạch leakage. |

### 1.4 Tài liệu tham chiếu (References)
- [README.md](../README.md) — Tổng quan kiến trúc, phân công & cài đặt.
- [feature_description.md](./feature_description.md) — Từ điển chính thức 45 cột (5 metadata + 38 tabular + 2 raw text).
- [HANDOVER_CHECKLIST_TV4_TV5.md](./HANDOVER_CHECKLIST_TV4_TV5.md) — Checklist bàn giao chốt code freeze cho TV4 & TV5.
- [cohort_threshold_report.md](./reports/cohort_threshold_report.md) — Báo cáo TV2 chứng minh định lượng ngưỡng `MIN_NUM_VOTES = 100`.
- [TV1_TV2_IMDB_FIELDS.md](../data/sample/TV1_TV2_IMDB_FIELDS.md) — Đặc tả 16 trường chuẩn bàn giao TV1 → TV2.
- [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) và Bộ 5 Playbooks WBS: [TV1](./playbooks/TV1_data_engineering.md), [TV2](./playbooks/TV2_data_prep_features.md), [TV3](./playbooks/TV3_eda_modeling.md), [TV4](./playbooks/TV4_eval_xai_mlops.md), [TV5](./playbooks/TV5_api_ui_integration.md).
- Lưu trữ phiên bản kế hoạch v1.0 & v2.0 cũ: [expired/README.md](../expired/README.md).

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
        OND["ondemand.py (DuckDB + people_meta)"]
        SNAP["snapshot_job.py (Weekly)"]
        DB[("DuckDB / PostgreSQL")]
    end

    subgraph S2["TV2: Data Prep & 38+2 Features"]
        AUD["Cohort Threshold Audit (>=100)"]
        FT["FeatureTransformer (38 tab + 2 text)"]
        GOLD[("imdb_processed.{parquet,csv} + PeopleHistoryIndex")]
    end

    subgraph S3["TV3: EDA & Multimodal Modeling"]
        EDA["eda.py (Train-only EDA)"]
        PREP["preprocessing.py (38->35) + embeddings.py (Jina 256d)"]
        MOD["train.py (E01_TabM & E02_Jina_TabM) + inference.py"]
        HAND[("IMDb_Model_Handover/")]
    end

    subgraph S4["TV4: Eval, XAI & MLOps"]
        MET["metrics.py (Slices & Model Gate)"]
        MLF[("MLflow Tracking & Registry")]
        XAI["conformal.py (80% CI) + xai.py"]
        MON["Test 2025, Top-20 Errors, Drift (10 cols), Live Eval"]
    end

    subgraph S5["TV5: Serving, UI & Ops"]
        API["FastAPI + IMDbRatingPredictorAdapter"]
        UI["Streamlit Web UI (3 Tabs, English)"]
    end

    IMDB --> ING
    IMDB --> SNAP
    ING --> DB
    SNAP --> DB

    DB --> AUD
    DB --> FT
    FT --> GOLD

    GOLD --> EDA
    GOLD --> PREP
    PREP --> MOD
    MOD --> HAND
    MOD -->|"Import shared metrics"| MET
    HAND -->|"Log artifacts & Gate"| MLF

    GOLD --> MET
    HAND --> XAI
    XAI -->|"conformal_calibration.json"| HAND
    DB -->|"predictions vs rating_snapshots"| MON

    UI --> API
    API --> OND
    DB --> OND
    OND --> FT
    FT -->|"40-col row"| API
    HAND --> API
    API -->|"Persist predictions"| DB
```

### 2.2 Nhóm người dùng & Phân vai 5 thành viên (Stakeholders & Team Roles)

| Nhóm / Thành viên | Vai trò kỹ thuật | Phạm vi sở hữu trong SRS v3.0 |
| :--- | :--- | :--- |
| **Người dùng cuối** | End User | Nhập `imdb_id` hoặc `title` + `release_year` + `as_of_date` (tùy chọn) trên Web UI tiếng Anh để nhận điểm dự đoán, khoảng tin cậy 80%, Top-5 factors (tabular + `movie_text`) và theo dõi bảng đối chiếu phim thực tế. |
| **TV1 — Tran Tien Dung** | Data Engineer | Sở hữu `storage/` & `ingestion/` (`imdb_tsv.py`, `ondemand.py`, `snapshot_job.py`): DB chuẩn, nạp 4 tệp IMDb TSV (16 trường), tra cứu phim + `director`/`writer`/`cast` + `people_meta` on-demand, snapshot rating hằng tuần. |
| **TV2 — Ha Duc Duong** | ML Data & Feature Engineer | Sở hữu `preparation/` (`cleaners.py`, `cohort.py`, `history_features.py`, `transformer.py`): Cohort Threshold Audit (`>= 100`), FeatureTransformer **38 tabular + 2 text** đồng bộ 0-skew với Cell 6 TV3, `imdb_processed.{parquet,csv}`, `PeopleHistoryIndex` (gồm `people_meta`). |
| **TV3 — Lang Hong Nguyet Anh** | Data Scientist / ML Modeler | Sở hữu `modeling/` (`eda.py`, `preprocessing.py`, `embeddings.py`, `baselines.py`, `train.py`, `inference.py`): EDA trên `train`, TabularPreprocessor `38 → 35`, Frozen Jina v5 Nano 256d, `ConstantMedianBaseline` & `GenreMeanBaseline`, huấn luyện & xuất gói `IMDb_Model_Handover/` (`E01_TabM` & `E02_Jina_TabM`). |
| **TV4 — Tran Sy Nguyen** | ML Evaluation, XAI & MLOps Engineer | Sở hữu `evaluation/` (`metrics.py`, `registry.py`, `conformal.py`, `xai.py`, `error_analysis.py`, `drift.py`, `prospective.py`): Single Source of Truth metrics + Slice Audit + Model Gate, MLflow Registry, Split Conformal 80% (`conformal_calibration.json`), XAI local/global (`shap_summary.png`), Test 2025 độc lập, KS Drift (10 biến) & Prospective Live Eval. |
| **TV5 — Vu Nhat Minh Duong** | Backend, Frontend & Integration Engineer | Sở hữu `serving/` (`api.py`, `service.py` với `IMDbRatingPredictorAdapter`), `ui/app.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`: FastAPI production + startup warmup, Streamlit UI 3 tab tiếng Anh, Docker Compose 1 lệnh + HF cache, vận hành CI 3 tầng. |

### 2.3 Môi trường vận hành (Operating Environment)
- **Ngôn ngữ & Quản lý gói:** Python `>= 3.12`, quản lý phụ thuộc xác định qua `uv` ([pyproject.toml](../pyproject.toml) + `uv.lock`).
- **Cơ sở dữ liệu:** DuckDB `>= 1.0` + Parquet (`DATABASE_URL=duckdb:///data/processed/movierating.duckdb`).
- **Thư viện lõi v3.0:** `pydantic>=2.7`, `httpx>=0.27`, `duckdb>=1.0`, `pandas>=2.2`, `numpy>=1.26`, `scikit-learn>=1.5`, `torch>=2.8`, `tabm==0.0.3`, `transformers>=5.1`, `sentence-transformers>=5.2`, `peft>=0.15.2`, `shap>=0.45`, `mapie>=0.8`, `mlflow>=3.0`, `fastapi>=0.111`, `streamlit>=1.36`, `altair>=5.0`, `matplotlib>=3.9`, `joblib>=1.4`.
- **Hạ tầng triển khai & CI:** Container Linux (`python:3.12-slim`) qua Docker Compose (`mlflow`, `api`, `ui` + volume cache HuggingFace); CI chạy trên GitHub Actions `ubuntu-latest`.

### 2.4 Ràng buộc thiết kế & Pháp lý (Design & Implementation Constraints)
1. **Pháp lý nguồn dữ liệu & Model:** Chỉ dùng IMDb Non-Commercial Datasets (`.tsv.gz`) và `jinaai/jina-embeddings-v5-text-nano-text-matching` theo điều khoản phi thương mại/học thuật; nghiêm cấm HTML scraping.
2. **Chống rò rỉ thời gian (`as-of t₀`):** Lịch sử đạo diễn/diễn viên chỉ tính trên các phim có `prev_release_year < current_release_year`, `averageRating ∈ [1.0, 10.0]` và `numVotes >= 100`.
3. **Khóa kín tập `Test 2025`:** Toàn bộ EDA, chọn 32 cột, fit median/z-score và early stopping chỉ dùng `Train (<=2023)` & `Val (2024)`; `Test 2025` chỉ chấm độc lập sau khi đóng băng mô hình.
4. **Đồng nhất đường dẫn đặc trưng:** Batch training và Online serving bắt buộc đi qua cùng lớp `FeatureTransformer` (40 cột: 38 tabular + `primary_title` + `movie_text`) và không fit lại preprocessing khi inference.

---

## 3. Yêu cầu Giao diện Biên (External Interface Requirements)

### 3.1 Giao diện Người dùng (Web UI — TV5, 100% tiếng Anh)
Ứng dụng Streamlit (`http://localhost:8501`, [ui/app.py](../ui/app.py)) cung cấp 3 tab:
1. **Tab 1 — Predict New Movie:** Preset demo + Form nhập `IMDb ID` hoặc `Movie Title`, `Release Year`, `As-of Date` (tùy chọn); hiển thị `predicted_rating`, `80% prediction interval`, `model_version`, `data_source`, `warnings`, và biểu đồ Altair ngang Top-5 `Key Factors`.
2. **Tab 2 — Analytics (2015–2025):** Tự động hiển thị TV2 Cohort Audit (`cohort_threshold_audit.{png,csv}`, `cohort_threshold_tradeoff.csv`), TV3 EDA (`docs/reports/eda_*.png`), `model_comparison.csv`, và TV4 Global Attribution (`shap_summary.png`).
3. **Tab 3 — Live Tracking:** Đọc `GET /predictions/history`, hiển thị 4 KPI (`Total Predictions`, `With Actual Rating`, `Empirical Coverage (80%)`, `Live MAE`) và tô màu trạng thái `Within interval` / `Outside interval`.

### 3.2 Giao diện Lập trình Ứng dụng (REST API — TV5)

| Endpoint | Method | Input | Output (`200 OK`) | Mã lỗi chuẩn |
| :--- | :--- | :--- | :--- | :--- |
| `/health` | `GET` | Không | `{"status": "ok", "mode": "mock" \| "production"}` | — |
| `/predict` | `POST` | `PredictRequest` JSON (bắt buộc `imdb_id` hoặc `title`; tùy chọn `release_year`, `as_of_date`) | `PredictResponse` JSON (`imdb_id`, `title`, `as_of_date`, `predicted_rating ∈ [1, 10]`, `confidence_interval`, `top_factors`, `model_version`, `data_source`, `warnings`) | `422` (payload sai), `404` (`MovieNotFoundError`), `503` (`ServiceNotReadyError`) |
| `/predictions/history` | `GET` | Query param `limit` (`1..500`, mặc định `50`) | Danh sách JSON từ bảng `predictions` join `rating_snapshots` mới nhất | `422` (`limit` sai), `503` (DB chưa sẵn sàng) |

### 3.3 Giao diện Dữ liệu & Lưu trữ (Data Contracts)
- **Raw DB Contract ([db.py](../src/movierating/storage/db.py)):** 5 bảng hoạt động chính `movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `predictions`.
- **TV1 → TV2 Handoff Contract ([TV1_TV2_IMDB_FIELDS.md](../data/sample/TV1_TV2_IMDB_FIELDS.md)):** 16 trường IMDb chuẩn.
- **Gold Processed Dataset Contract ([feature_description.md](./feature_description.md) & `imdb_feature_schema.json`):**
  - File chuẩn: `data/processed/imdb_processed.parquet` (8.22 MB) & `data/processed/imdb_processed.csv` (23.01 MB) — **54,456 dòng × 45 cột**.
  - **5 cột Metadata:** `tconst`, `release_year`, `split`, `target_rating`, `eval_num_votes`.
  - **38 cột Tabular Feature `X`:** `runtime_minutes` (1) + 26 `genre_*` + 6 lịch sử nhân sự (`director` rank-1 & `cast` top-3 weighted pool) + 5 tuổi nhân sự `AGE_COLUMNS` (`[0, 110]`).
  - **2 cột Raw Text:** `primary_title`, `movie_text` (0% null, khớp tuyệt đối Cell 6).
- **Serving & Model Handover Artifacts (`models/`):**
  - `models/people_history_index.joblib` (chứa lịch sử đạo diễn/diễn viên + `people_meta` O(1)) & `models/people_history_latest.parquet`.
  - `models/IMDb_Model_Handover/`: `E02_Jina_TabM.pt`, `E01_TabM.pt`, `tabular_preprocessing.npz`, `text_preprocessing.npz`, `embedding_config.json`, `selected_features.json`, `validation_results.csv`, `inference.py`, `conformal_calibration.json` (từ TV4).

---

## 4. Yêu cầu Chức năng (Functional Requirements — 22 FRs)

> **MoSCoW:** `M` = Must Have, `S` = Should Have.  
> **Trạng thái (`2026-12-09`):** `Verified` (đã có code + test xanh), `In Progress` (đang triển khai/chờ ghép artifact), `Planned` (chưa cài đặt — stub).

### 4.1 Phân hệ Thu thập & Lưu trữ Dữ liệu — Data Engineering (TV1 — 4 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-DE-01`** | `M` | Khởi tạo & quản lý lược đồ CSDL chuẩn ([db.py](../src/movierating/storage/db.py)) hỗ trợ `DATABASE_URL`. | [test_db_contract.py](../tests/contracts/test_db_contract.py) xanh 100%. | `Verified` |
| **`FR-DE-02`** | `M` | Streaming download & nạp idempotent 4 tệp IMDb TSV ([imdb_tsv.py](../src/movierating/ingestion/imdb_tsv.py)), giữ đủ 16 trường chuẩn TV1 → TV2. | `236,029` phim raw (`126,036` có rating, `54,456` `>= 100` votes); [test_determinism_idempotency.py](../tests/ml_invariants/test_determinism_idempotency.py) xanh. | `Verified` |
| **`FR-DE-03`** | `M` | Cung cấp `fetch_movie_ondemand()` ([ondemand.py](../src/movierating/ingestion/ondemand.py)) tra cứu metadata + `director_nconsts`, `writer_nconsts`, `cast_nconsts` (xếp theo `ORDER BY ordering, nconst`) + `people_meta` từ DuckDB, ném `MovieNotFoundError` khi không tồn tại. | [test_ingestion_connectors.py](../tests/unit/test_ingestion_connectors.py) & [test_real_service_e2e.py](../tests/contracts/test_real_service_e2e.py) xanh 100%. | `Verified` |
| **`FR-DE-04`** | `M` | Tác vụ định kỳ `run_rating_snapshot_job()` ([snapshot_job.py](../src/movierating/ingestion/snapshot_job.py)) cập nhật `rating_snapshots` cho mọi `tconst` trong bảng `predictions`. | Unit test xanh; chạy thực tế cùng TV4 ở bước Prospective Live Eval. | `Verified` *(Unit)* / `Planned` *(Live)* |

### 4.2 Phân hệ Tiền xử lý & Kỹ nghệ Đặc trưng — Data Preparation & Features (TV2 — 5 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-DP-01`** | `M` | Làm sạch đặc trưng tĩnh IMDb ([cleaners.py](../src/movierating/preparation/cleaners.py), [transformer.py](../src/movierating/preparation/transformer.py)): `runtime_minutes ∈ [30, 360]` và 26 thể loại `genre_*` (đã tỉa bỏ code budget/FX v1.0 sang `expired/`). | [test_cleaners.py](../tests/unit/test_cleaners.py) & [test_dirty_edge_resilience.py](../tests/ml_invariants/test_dirty_edge_resilience.py) xanh 100%. | `Verified` |
| **`FR-DP-02`** | `M` | Tính 6 lịch sử nhân sự **nghiêm ngặt `as-of t₀`** ([history_features.py](../src/movierating/preparation/history_features.py)): `director` rank-1 (`ORDER BY ordering, nconst`), `cast` top-3 **weighted pooled mean** `sum(prev_sum)/sum(prev_n)`, rating hợp lệ `[1, 10]` & `num_votes >= 100`, debut giữ `NaN`. | [test_history_and_cohort.py](../tests/unit/test_history_and_cohort.py) & [test_anti_leakage.py](../tests/ml_invariants/test_anti_leakage.py) xanh 100%. | `Verified` |
| **`FR-DP-03`** | `M` | Lọc cohort (`num_votes >= 100`, `averageRating ∈ [1, 10]`), gán Temporal Split rời rạc, khóa cứng cột cấm và hỗ trợ `extract_feature_matrix(df, include_text=False\|True)` ([cohort.py](../src/movierating/preparation/cohort.py)). | [test_feature_table_contract.py](../tests/contracts/test_feature_table_contract.py) xanh 100% (`54,456` phim). | `Verified` |
| **`FR-DP-04`** | `M` | Báo cáo kiểm định định lượng ngưỡng `MIN_NUM_VOTES = 100` trên 126,036 phim. | [cohort_threshold_report.md](./reports/cohort_threshold_report.md), `cohort_threshold_audit.{png,csv,json}`, `cohort_threshold_tradeoff.csv`. | `Verified` |
| **`FR-DP-05`** | `M` | Đóng gói `FeatureTransformer` xuất **45 cột batch** (5 metadata + **38 tabular** gồm 5 `AGE_COLUMNS` `[0, 110]` + **2 raw text** `primary_title`, `movie_text`) và **40 cột serving** dùng chung `PeopleHistoryIndex` (kèm `people_meta` O(1)). | Đối chiếu trực tiếp trên `54,456 × 40` cột với SQL Cell 6 của notebook TV3: **`0` sai lệch (`atol=1e-12` + exact text)**; [test_train_serving_skew.py](../tests/ml_invariants/test_train_serving_skew.py) xanh 100%. | `Verified` |

### 4.3 Phân hệ EDA & Mô hình hóa Đa phương thức — Modeling (TV3 — 4 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-ML-01`** | `M` | Pipeline EDA chỉ trên `train` ([eda.py](../src/movierating/modeling/eda.py)): xuất biểu đồ `eda_*.png` (target, genres, missing, Spearman heatmap, MI, text length) + CSV thống kê & độ phủ 6 trường `movie_text`. | `test_ac04_baselines_and_eda_train_only` xanh; biểu đồ `eda_*.png` hiển thị trực tiếp trên Tab 2 UI. | `Verified` *(Code)* / `Run Export` |
| **`FR-ML-02`** | `M` | Cài đặt `split_by_year()` ([train.py](../src/movierating/modeling/train.py)), 2 baseline gọn (`ConstantMedianBaseline`, `GenreMeanBaseline` — [baselines.py](../src/movierating/modeling/baselines.py)), `TabularPreprocessor` `38 → 35` ([preprocessing.py](../src/movierating/modeling/preprocessing.py)) và `encode_movie_texts` + `TextEmbeddingScaler` + fusion `291d` ([embeddings.py](../src/movierating/modeling/embeddings.py)). | Gỡ `xfail` ở `test_temporal_split_strictly_ordered` xanh; [test_modeling_tv3.py](../tests/unit/test_modeling_tv3.py) pass 100%. | `Verified` |
| **`FR-ML-03`** | `M` | Huấn luyện & đối chứng công bằng `E01_TabM` (35d) và `E02_Jina_TabM` (291d, `< 1M` params, Huber loss, `target_offset`, early stopping Val 2024 MAE, dùng chung `compute_regression_metrics()` từ TV4). | Real TabM smoke test (`test_tabm_beats_median_baseline_and_roundtrips_checkpoint`) xanh trên CPU; kết quả Test 2025 thực nghiệm trong notebook: **E02 MAE `0.78583`, RMSE `1.06401`, R² `0.42766`**. | `Verified` |
| **`FR-ML-04`** | `M` | Cung cấp `IMDbRatingPredictor` chuẩn & `export_handover_package()` ([inference.py](../src/movierating/modeling/inference.py)) đóng gói `IMDb_Model_Handover/` (`.pt`, `.npz`, `embedding_config.json`, `selected_features.json`, `inference.py`) cắm thẳng vào `IMDbRatingPredictorAdapter`. | `test_ac05_real_tabm_run_experiments_export_and_serving_adapter` xanh (`atol=1e-5`); cần đặt gói zip thật vào `models/IMDb_Model_Handover/`. | `Verified` *(Code)* / `Pending Zip Drop` |

### 4.4 Phân hệ Kiểm định Độc lập, Giải thích AI & MLOps — Eval, XAI & MLOps (TV4 — 5 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-EV-01`** | `M` | Thư viện đánh giá thống nhất ([metrics.py](../src/movierating/evaluation/metrics.py)): `compute_regression_metrics()`, `should_promote_model()`, `relative_improvement()`, `evaluate_by_slices()` (`votes_col="eval_num_votes"`). | [test_metrics_and_gate.py](../tests/unit/test_metrics_and_gate.py) xanh 100%. | `Verified` |
| **`FR-EV-02`** | `M` | Quản trị MLflow Tracking & Model Promotion Gate ([registry.py](../src/movierating/evaluation/registry.py)): đã có bản sklearn; bổ sung `log_handover_run()` log gói `IMDb_Model_Handover/` PyTorch của TV3 + kiểm tra leakage trên `selected_features.json`. | [test_tv4_registry.py](../tests/unit/test_tv4_registry.py) xanh; bổ sung test cho `log_handover_run()`. | `In Progress` *(Sklearn Done; PyTorch Handover Pending)* |
| **`FR-EV-03`** | `M` | Split Conformal Prediction 80% ([conformal.py](../src/movierating/evaluation/conformal.py)): hiệu chỉnh phần dư `Val 2024` của `E02_Jina_TabM` ($\alpha = 0.20$) và xuất `models/IMDb_Model_Handover/conformal_calibration.json`. | Unit tests `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; Empirical Coverage `Test 2025` đạt `[75.0%, 85.0%]`. | `Planned` |
| **`FR-EV-04`** | `M` | XAI cục bộ & toàn cục ([xai.py](../src/movierating/evaluation/xai.py)): hoàn thiện `build_explainer()` / `explain_single()` (gỡ nốt `xfail` cuối ở `test_shap_explain_single_matches_prediction`) và xuất `docs/reports/shap_summary.png` trên `Test 2025` cho `E02_Jina_TabM`. | Toàn repo đạt **`0 xfailed`**; `docs/reports/shap_summary.png` hiển thị được trên Tab 2 UI. | `Planned` |
| **`FR-EV-05`** | `M` | Chấm khóa `Test 2025` + Top-20 Error Analysis ([error_analysis.py](../src/movierating/evaluation/error_analysis.py)), KS-test Drift trên **10 biến liên tục** ([drift.py](../src/movierating/evaluation/drift.py)), và Prospective Live Evaluation `2026+` ([prospective.py](../src/movierating/evaluation/prospective.py)). | Xuất đủ `model_comparison.csv`, `test_2025_evaluation.json`, `test_2025_slices.csv`, `top20_errors_test2025.csv`, `drift_report.json`, `prospective_eval_2026.csv` + unit tests. | `Planned` |

### 4.5 Phân hệ API, Giao diện Web & Tích hợp Hệ thống — Serving, UI & Ops (TV5 — 4 FRs)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-SV-01`** | `M` | REST API FastAPI ([api.py](../src/movierating/serving/api.py)): `/health`, `POST /predict`, `GET /predictions/history`, mã lỗi `404`/`422`/`503`. | [test_api_contracts.py](../tests/contracts/test_api_contracts.py) xanh 100%. | `Verified` |
| **`FR-SV-02`** | `M` | `MockPredictionService` + `RealPredictionService` + `IMDbRatingPredictorAdapter` ([service.py](../src/movierating/serving/service.py)) nối trọn luồng `TV1 DuckDB → TV2 40-col → TV3 TabM+Jina + Conformal + Top-5 Occlusion Factors → DB predictions`; tự phát hiện `models/IMDb_Model_Handover/` khi `USE_MOCK=false`. | [test_real_service_e2e.py](../tests/contracts/test_real_service_e2e.py) xanh 5/5; còn đồng bộ cảnh báo tiếng Anh và chạy test với `.pt` thật. | `Verified` *(Adapter E2E)* / `Pending Real Weights` |
| **`FR-SV-03`** | `M` | Giao diện Streamlit 3 tab **100% tiếng Anh** ([ui/app.py](../ui/app.py)): Tab 1 Predict + Altair Top-5 Factors, Tab 2 Analytics, Tab 3 Live Tracking + 4 KPI. | Unit tests UI helper trong `test_api_contracts.py` xanh 100%. | `Verified` *(Mock)* / `Pending Live Demo` |
| **`FR-SV-04`** | `M` | Đóng gói `mlflow`, `api`, `ui` qua [Dockerfile](../Dockerfile) & [docker-compose.yml](../docker-compose.yml) (đồng bộ `tabm`/`peft`/`matplotlib` vào `pyproject.toml`/`uv.lock`, cache HF, `start_period=120s`) và duy trì [ci.yml](../.github/workflows/ci.yml) xanh 100%. | `docker compose up --build` với `USE_MOCK=false` chạy sạch trên ≥ 2 máy; CI 3 tầng xanh `0 xfailed`. | `In Progress` |

---

## 5. Yêu cầu Phi Chức năng (Non-Functional Requirements — 19 NFRs)

### 5.1 Chất lượng Mô hình & Tính Nghiêm ngặt Khoa học ML

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-ML-01`** | **Hiệu năng dự đoán & Model Gate** | `E02_Jina_TabM` giảm `Val 2024 MAE` tối thiểu **`>= 5.0%`** so với `ConstantMedianBaseline` và vượt `E01_TabM` trên `Test 2025` (thực nghiệm: MAE `0.78583` vs `0.80016`, R² `0.42766` vs `0.40513`). | TV3, TV4 | `model_comparison.csv`, `should_promote_model()`, `test_2025_evaluation.json` |
| **`NFR-ML-02`** | **Chống rò rỉ dữ liệu tuyệt đối** | **0** cột cấm trong `X`; biến đổi nhãn `2025` gây sai khác **`0.0`** lên lịch sử các năm trước; `TabularPreprocessor` & `TextEmbeddingScaler` chỉ `fit` trên `train`; `Test 2025` chỉ chấm độc lập sau freeze. | TV2, TV3, TV4 | `test_anti_leakage.py`, `test_modeling_tv3.py` |
| **`NFR-ML-03`** | **Quản trị độ ổn định nhãn (`>= 100`)** | Ngưỡng `MIN_NUM_VOTES = 100` áp dụng nhất quán ở cả cohort và `history_features`, kèm kiểm định định lượng. | TV2 | `docs/reports/cohort_threshold_report.md` |
| **`NFR-ML-04`** | **Độ chuẩn xác Conformal (80%)** | 100% dự đoán thỏa `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; Empirical Coverage trên `Test 2025` đạt **`[75.0%, 85.0%]`**. | TV4 | `conformal.py` unit tests + `test_2025_evaluation.json` |
| **`NFR-ML-05`** | **Tính nhất quán giải thích (XAI)** | TreeExplainer thỏa additivity `<= 1e-3`; `IMDbRatingPredictorAdapter` trả Top-5 occlusion factors hữu hạn gồm cả tabular và `movie_text` giảm dần theo `|impact|`. | TV4, TV5 | `test_behavioral_smoke.py`, `test_real_service_e2e.py` |
| **`NFR-ML-06`** | **Train-Serving Skew Parity** | 40 cột serving (`38 tabular + 2 text`) giữa batch TV2, SQL Cell 6 notebook TV3 và `transform_single_movie()` khớp **100%** (`max |ΔX| < 1e-12`, exact string match). | TV2, TV3, TV5 | `test_ac01_notebook_cell6_sql_exact_parity`, `test_train_serving_skew.py` |
| **`NFR-ML-07`** | **Minh bạch theo Lát cắt (Slice Fairness)** | Báo cáo `Test 2025` tách rõ sai số theo `eval_num_votes` (`100–999` vs `>= 1000`), `is_debut_director`, `is_debut_cast` và các `genre_*` lớn. | TV4 | `evaluate_by_slices()` + `test_2025_slices.csv` |

### 5.2 Hiệu năng, Độ tin cậy, Bảo trì & Bảo mật

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-PF-01`** | **Độ trễ suy luận trực tuyến** | `PeopleHistoryIndex.lookup()` `< 5 ms`; TV1+TV2 (`fetch` + `transform_single_movie`) `< 60 ms` (đo thực tế `34.9 ms`); toàn luồng `POST /predict` ổn định trong ngân sách demo (CPU Jina v5 Nano + TabM đo thực tế ở bước TV5-6). | TV2, TV5 | `test_train_serving_skew.py`, `[SMOKE-03]`, API logs |
| **`NFR-PF-02`** | **Thông lượng Batch Rebuild** | Batch `500` phim `< 3.0 s`; rebuild toàn bộ `54,456 × 45` phim `< 60 s` trên CPU (đo thực tế `48 s`). | TV2 | `[SMOKE-03]` & CLI rebuild |
| **`NFR-PF-03`** | **Ngân sách tài nguyên & Startup Caching** | Nạp `PeopleHistoryIndex`, `TabM` (`< 1M` params) và frozen Jina v5 Nano **1 lần duy nhất khi startup**; mục tiêu process `<= 4 GiB` RAM / `<= 4 GiB` VRAM khi train và vận hành mượt trong Docker Compose. | TV3, TV5 | `docker stats`, `resource_usage.csv`, API startup logs |
| **`NFR-RL-01`** | **Idempotency khi nạp dữ liệu** | Chạy lặp `ingest_imdb_to_db()` / `run_rating_snapshot_job()` tạo **0** bản ghi trùng. | TV1 | `test_determinism_idempotency.py` |
| **`NFR-RL-02`** | **Xử lý lỗi & Suy giảm duyên dáng** | Không lộ `HTTP 500` trần; trả rõ `404`/`422`/`503`; debut/thiếu runtime vẫn dự đoán hợp lệ kèm `warnings`. | TV5, TV2 | `test_api_contracts.py`, `test_real_service_e2e.py` |
| **`NFR-RL-03`** | **Chống chịu dữ liệu bẩn** | **0** giá trị `+Inf/-Inf`; tuổi ngoài `[0, 110]` & runtime ngoài `[30, 360]` về `NaN`; thiếu text/người về `'Unknown'`. | TV2, TV3 | `test_dirty_edge_resilience.py` |
| **`NFR-RL-04`** | **Tính tái lập (Reproducibility)** | Pin `SEED = 42`, SHA-256 input fingerprint cho embedding cache, batch bất biến theo thứ tự dòng, checkpoint round-trip khớp `atol=1e-5`. | TV2, TV3, TV4 | `test_determinism_idempotency.py`, `test_modeling_tv3.py` |
| **`NFR-MT-01`** | **Chuẩn mã nguồn** | `uv run ruff check src tests ui` và `ruff format --check` đạt **0** lỗi (exclude `expired/`, `notebooks/`). | Cả 5 TV | CI Gate 1 |
| **`NFR-MT-02`** | **Cổng Kiểm định 3 tầng (CI Gate)** | 100% PR pass 3 tầng CI; cấm `@pytest.mark.skip`; trước Code Freeze số `xfail` phải về **`0`**. | Cả 5 TV (TV5) | `.github/workflows/ci.yml` |
| **`NFR-SC-01`** | **Bảo mật & Truy vấn an toàn** | 0 secret cứng trong code; cấu hình qua `.env`; Pydantic v2 cho mọi HTTP input; 100% SQL parameterized (`?`). | Cả 5 TV | Code review + `.gitignore` |
| **`NFR-PO-01`** | **Triển khai đa nền tảng 1 lệnh** | Chạy đồng nhất trên Windows/macOS/Linux qua `uv sync --frozen` và `docker compose up --build`. | TV5 | Test chéo ≥ 2 máy |
| **`NFR-OB-01`** | **Truy vết & Nhật ký vận hành** | Mọi dự đoán lưu vào bảng `predictions`; log latency từng chặng (`fetch_ms`, `transform_ms`, `infer_shap_ms`, `total_ms`); runs & artifacts quản trị trên MLflow. | TV4, TV5 | Bảng `predictions` + MLflow UI + API logs |

---

## 6. Ma trận Truy vết Yêu cầu & Tiến độ 5 Thành viên (`2026-12-09`)

| Thành viên | Yêu cầu Chức năng (FR) | Thư mục / File sở hữu | Tiến độ hiện tại |
| :--- | :--- | :--- | :--- |
| **TV1** *(Data Eng)* | `FR-DE-01..04` (4 FRs) | `storage/db.py`, `ingestion/{imdb_tsv,ondemand,snapshot_job}.py` | **95% Verified** *(còn chạy live `snapshot_job` cùng TV4)* |
| **TV2** *(Data Prep & 38+2 Features)* | `FR-DP-01..05` (5 FRs) | `preparation/{cleaners,cohort,history_features,transformer}.py`, `docs/feature_description.md` | **100% Verified (5/5 FRs)** *(0 sai lệch trên 54,456 × 40 cột vs notebook TV3)* |
| **TV3** *(EDA & Jina+TabM Modeling)* | `FR-ML-01..04` (4 FRs) | `modeling/{eda,preprocessing,embeddings,baselines,train,inference}.py` | **95% Verified** *(code + real TabM smoke pass; đặt zip `IMDb_Model_Handover/` vào `models/`)* |
| **TV4** *(Eval, XAI & MLOps)* | `FR-EV-01..05` (5 FRs) | `evaluation/{metrics,registry,conformal,xai,error_analysis,drift,prospective}.py` | **~35% Verified** *(`metrics.py` & `registry.py` sklearn xong; xem Checklist TV4-1..TV4-6)* |
| **TV5** *(API, UI & Ops)* | `FR-SV-01..04` (4 FRs) | `serving/{api,service}.py`, `ui/app.py`, `Dockerfile`, `docker-compose.yml`, `ci.yml` | **~80% Verified** *(API + Adapter + English UI xong; xem Checklist TV5-1..TV5-6)* |

---

## 7. Kế hoạch Nghiệm thu theo 3 Cổng Phát hành (Release Gates)

1. **Gate 2A — TV1–TV3 Alignment & Adapter Readiness *(Đã hoàn tất `2026-12-09`)*:**
   - TV2 đồng bộ 0-skew với Cell 6 TV3 (`54,456 × 45`); TV3 cơ cấu xong `modeling/` + pass real TabM smoke; TV5 tích hợp `IMDbRatingPredictorAdapter` + đổi `ui/app.py` sang tiếng Anh.
2. **Gate 2B — TV4 Sign-off & Code Freeze (`v1.0-code-freeze`):**
   - TV4 hoàn tất `TV4-1`..`TV4-6` (chi tiết tại [HANDOVER_CHECKLIST_TV4_TV5.md](./HANDOVER_CHECKLIST_TV4_TV5.md)), xuất `conformal_calibration.json`, `shap_summary.png`, `model_comparison.csv`, `test_2025_*`, `drift_report.json`, `prospective_eval_2026.csv`.
   - TV5 hoàn tất `TV5-1`..`TV5-5` (`pyproject.toml`/`uv.lock`, `DATABASE_URL`, Docker HF cache + healthcheck, `ci.yml`).
   - **Điều kiện qua Gate 2B:** **`0`** test `xfail` còn sót; CI xanh 100%; `ruff check` & `ruff format --check` = 0.
3. **Gate 3 — End-to-End Production Deploy, Demo & Report:**
   - `docker compose up --build` với `USE_MOCK=false` chạy thông trên ≥ 2 máy; vượt qua đủ 4 kịch bản demo trên `http://localhost:8501`; hoàn tất báo cáo & slide thuyết trình từ 100% số liệu đã kiểm chứng.
