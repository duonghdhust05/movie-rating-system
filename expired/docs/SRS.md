# Software Requirements Specification (SRS)
## Movie Rating Prediction System — Pre-Release IMDb Rating Prediction (`as-of t₀`, 2026–2027)

| Trường thông tin | Chi tiết |
| :--- | :--- |
| **Mã tài liệu** | `SRS-MRS-2026-001` |
| **Phiên bản** | `v1.0.0` *(Retroactive Baseline Wave 0–2D + Forward Specification Wave 2E–3)* |
| **Chuẩn áp dụng** | ISO/IEC/IEEE 29148:2018 (kế thừa IEEE 830) + ISO/IEC 25010 + ML Systems Engineering |
| **Ngày lập** | `2026-12-06` |
| **Quy mô** | Đồ án môn học tiệm cận Đồ án Tốt nghiệp (5 thành viên — End-to-End ML System) |
| **Mốc đồng bộ mã nguồn** | `main` (`4668606` — PR #7: Full 54.456 Wikidata Backfill, 92 clean features, `0` C901 warnings) & [ADR-0001](./adr/0001-multi-source-ingestion-and-resolution.md) |
| **Trạng thái** | `Approved Baseline v1.0` (chính thức hóa Wave 0–2D & đặc tả nghiệm thu Wave 2E–3) |

> [!NOTE]
> **Tính minh bạch tiến độ (Retroactive + Forward Baseline):** Tài liệu này được thiết lập chính thức tại điểm bản lề của dự án (khi TV1 & TV2 đã hoàn thành tầng dữ liệu Bronze/Silver/Gold và TV3, TV4, TV5 bước vào pha Modeling, Evaluation/XAI/MLOps và Integration). Mọi yêu cầu đều gắn trạng thái xác minh thực tế (`Verified`, `In Progress`, `Planned`) đối chiếu trực tiếp với mã nguồn, test và báo cáo định lượng trong repository.

---

## 1. Giới thiệu (Introduction)

### 1.1 Mục đích (Purpose)
Tài liệu Đặc tả Yêu cầu Phần mềm (SRS) này định nghĩa đầy đủ, rõ ràng và kiểm chứng được toàn bộ **Yêu cầu Chức năng (Functional Requirements — FR)**, **Yêu cầu Phi Chức năng (Non-Functional Requirements — NFR)** và **Hợp đồng Giao diện Biên (Interface Contracts)** cho hệ thống **Movie Rating Prediction System**. Tài liệu phục vụ 3 đối tượng chính:
1. **Nhóm phát triển 5 thành viên (TV1–TV5):** Làm căn cứ phân định ranh giới sở hữu (ownership), điều kiện bàn giao (handoff) và tiêu chí nghiệm thu (Definition of Done) cho từng module.
2. **Quy trình kiểm thử & CI/CD:** Làm nguồn chân lý duy nhất để ánh xạ yêu cầu xuống bộ kiểm thử 3 tầng (*3-Tier Pipeline Gate*: Unit, Contracts, ML Invariants & Behavioral Smoke).
3. **Hội đồng đánh giá / Giảng viên hướng dẫn:** Cung cấp chuẩn mực đánh giá minh bạch theo quy trình kỹ nghệ phần mềm và kỹ nghệ hệ thống học máy (ML Systems Engineering).

### 1.2 Phạm vi hệ thống (Scope)

**Trong phạm vi (In-Scope):**
- Thu thập hợp pháp và lưu trữ đa nguồn dữ liệu phim điện ảnh (`titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`) từ IMDb Non-Commercial Datasets, Wikidata SPARQL (`P345`, `P577`, `P179`, `P364`, `P2130`, `P495`, `P272`), MediaWiki Revisions API (`as-of t₀`) và tùy chọn TMDB Fallback (`supports_as_of = False`).
- Tiền xử lý, hợp nhất thực thể đa nguồn (Entity Resolution & Survivorship), tạo đặc trưng lịch sử đạo diễn/diễn viên `as-of t₀`, nhúng ngữ nghĩa tóm tắt nội dung (`all-MiniLM-L6-v2` + PCA) và kiến trúc plugin `FeatureBlock` bảo đảm không rò rỉ dữ liệu tương lai (*Zero Temporal Data Leakage*).
- Phân tích khám phá dữ liệu (EDA 2015–2025), huấn luyện, so sánh đa họ mô hình (Baselines, Random Forest, LightGBM, XGBoost, CatBoost), thí nghiệm bóc tách (Ablation Study) và tối ưu siêu tham số (Optuna) tuân thủ chia tập theo thời gian (*Temporal Split*).
- Kiểm định mô hình độc lập trên tập `Test 2025` khóa chặt, giải thích cục bộ và toàn cục bằng **SHAP**, ước lượng khoảng tin cậy 80% bằng **Conformal Prediction (MAPIE)**, quản trị vòng đời mô hình trên **MLflow Registry** kèm **Model Promotion Gate**, phân tích sai số Top-20, phát hiện **Data Drift (KS-test)** và **Prospective Live Evaluation** trên phim mới `2026+`.
- Cung cấp REST API (**FastAPI**), giao diện Web 3 tab (**Streamlit**), đóng gói **Docker Compose** và kiểm định tự động **GitHub Actions CI**.

**Ngoài phạm vi (Out-of-Scope):**
- Không dự đoán điểm cho TV Series, tập phim truyền hình, trò chơi điện tử hoặc nội dung `isAdult = 1`.
- Không cào HTML trực tiếp từ trang web IMDb (vi phạm Điều khoản sử dụng và cơ chế bảo vệ WAF).
- Không sử dụng các trường hậu phát hành (`num_votes`, `worldwide_gross`, `domestic_gross`, `awards`, `num_user_reviews`, `num_critic_reviews`) làm biến đầu vào `X`.
- Không triển khai hệ thống đăng nhập/phân quyền người dùng (AuthN/AuthZ), thanh toán, hay cụm Kubernetes đa vùng chịu tải cao (vượt phạm vi đồ án học thuật MVP).

### 1.3 Thuật ngữ & Từ viết tắt (Definitions, Acronyms, Abbreviations)

| Thuật ngữ | Định nghĩa trong phạm vi dự án |
| :--- | :--- |
| **`t₀` & `as-of t₀`** | Mốc thời gian dự đoán (`release_date + PREDICTION_OFFSET_DAYS`, mặc định `0`; hỗ trợ linh hoạt `T-7` cho Prospective Eval). Chỉ dữ liệu tồn tại trước hoặc bằng `t₀` được phép dùng làm đầu vào `X`. |
| **`tconst` / `nconst`** | Mã định danh duy nhất của phim (`tt...`) và cá nhân đạo diễn/diễn viên (`nm...`) trên IMDb. |
| **Bronze / Silver / Gold** | Kiến trúc 3 tầng dữ liệu theo [ADR-0001](./adr/0001-multi-source-ingestion-and-resolution.md): Bronze (`source_enrichment_raw`, `movies_raw`), Silver (`wiki_revisions` có `field_provenance`), Gold (`feature_table.parquet`). |
| **Temporal Split** | Chia tập theo mốc thời gian chặt: `Train (<= 2023)`, `Validation (2024)`, `Test (2025)` khóa chặt, `Prospective (2026+)`. |
| **Proxy Leakage** | Rò rỉ gián tiếp qua biến trung gian tuy có vẻ tồn tại tại `t₀` nhưng thực chất phình to theo độ nổi tiếng/số lượt vote sau phát hành (vd tổng số bản dịch `akas_count`, nhà phát hành VOD `P750`). |
| **Train-Serving Skew** | Sai lệch về schema, kiểu dữ liệu hoặc giá trị số giữa pipeline tạo đặc trưng batch lúc huấn luyện và pipeline đơn lẻ lúc dự đoán trực tuyến. |
| **Conformal Prediction** | Phương pháp bọc ngoài mô hình hồi quy (dùng `MAPIE` hiệu chỉnh trên `Val 2024`) để tạo khoảng tin cậy `[ci_lower, ci_upper]` có bảo chứng xác suất bao phủ `1 - alpha` (mặc định `80%`). |
| **SHAP** | *SHapley Additive exPlanations* — phân rã đóng góp cộng/trừ của từng đặc trưng vào giá trị dự đoán so với `expected_value`. |
| **Model Promotion Gate** | Cổng kiểm duyệt tự động chỉ cho phép gán nhãn `Production` trên MLflow khi mô hình vượt `baseline_mae` tối thiểu `5%` và vượt qua kiểm định chất lượng. |
| **Prospective Evaluation** | Đánh giá xuôi theo thời gian thực: ghi nhận dự đoán kèm timestamp cho phim mới `2026+` trước khi đủ vote, sau 1–3 tuần đối chiếu với `rating_snapshots` thật. |

### 1.4 Tài liệu tham chiếu (References)
- [README.md](../README.md) — Tổng quan kiến trúc, ownership & trạng thái WBS.
- [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./playbooks/00_MASTER_GUIDE_AND_PRE_WAVE0.md) — Bộ 5 Hợp đồng v0.1 & Quyết định Wave 0.
- [0001-multi-source-ingestion-and-resolution.md](./adr/0001-multi-source-ingestion-and-resolution.md) — ADR-0001 kiến trúc đa nguồn Bronze, Survivorship & `FeatureBlock`.
- Bộ 5 Playbooks thành viên: [TV1](./playbooks/TV1_data_engineering.md), [TV2](./playbooks/TV2_data_prep_features.md), [TV3](./playbooks/TV3_eda_modeling.md), [TV4](./playbooks/TV4_eval_xai_mlops.md), [TV5](./playbooks/TV5_api_ui_integration.md).
- Mã nguồn hợp đồng lõi: [config.py](../src/movierating/config.py), [schemas.py](../src/movierating/schemas.py), [db.py](../src/movierating/storage/db.py).
- Báo cáo kiểm định mới nhất: [refactor_after_scorecard.json](./reports/refactor_after_scorecard.json), [ablation_wikidata_extended_val2024.json](./reports/ablation_wikidata_extended_val2024.json), [wikidata_extended_stats.json](./reports/wikidata_extended_stats.json).

---

## 2. Mô tả tổng quan hệ thống (Overall Description)

### 2.1 Kiến trúc tổng thể & Hai luồng vận hành (Batch Training vs. Online Serving)

```mermaid
flowchart LR
    subgraph EXT["Nguon du lieu ngoai"]
        IMDB["IMDb TSV Datasets"]
        WD["Wikidata SPARQL + MediaWiki API"]
        TMDB["TMDB API (Optional Fallback)"]
    end

    subgraph S1["TV1: Data Engineering"]
        ING["Batch Ingestion & SourceRegistry"]
        OND["fetch_movie_ondemand"]
        SNAP["snapshot_job (Weekly)"]
        DB[("DuckDB / PostgreSQL 7 Bang")]
    end

    subgraph S2["TV2: Data Prep & Features"]
        RES["Entity Resolution & Survivorship"]
        FT["FeatureTransformer + FeatureBlocks"]
        GOLD[("feature_table.parquet + Artifacts")]
    end

    subgraph S3["TV3: EDA & Modeling"]
        EDA["EDA 2015-2025"]
        MOD["Baselines, GBDT, Ablation, Optuna"]
    end

    subgraph S4["TV4: Eval, XAI & MLOps"]
        MET["Metrics, Slices & Model Gate"]
        MLF[("MLflow Tracking & Registry")]
        XAI["Conformal MAPIE + SHAP"]
        MON["Test 2025, Error Analysis, Drift, Live Eval"]
    end

    subgraph S5["TV5: Serving, UI & Ops"]
        API["FastAPI (/health, /predict, /history)"]
        UI["Streamlit Web UI (3 Tabs)"]
    end

    IMDB --> ING
    WD --> ING
    WD --> OND
    TMDB -.-> OND
    ING --> DB
    SNAP --> DB

    DB --> RES
    RES --> FT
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
    OND --> FT
    FT --> XAI
    XAI --> API
    API -->|"Persist predictions"| DB
```

### 2.2 Nhóm người dùng & Phân vai 5 thành viên (Stakeholders & Team Roles)

| Nhóm / Thành viên | Vai trò kỹ thuật chuẩn công nghiệp | Trách nhiệm chính |
| :--- | :--- | :--- |
| **Người dùng cuối** *(Nhà phát hành / Khán giả)* | End User | Nhập phim mới (`imdb_id` hoặc tên + năm + mốc `as_of_date` tùy chọn) trên Web UI để nhận điểm dự đoán, khoảng tin cậy 80%, Top-5 giải thích SHAP, và xem biểu đồ phân tích + bảng đối chiếu phim thực tế. |
| **TV1 — Tran Tien Dung** | Data Engineer | Sở hữu `storage/` & `ingestion/`: DB 7 bảng (Bronze/Silver), nạp IMDb TSV, Wikidata/Extended `as-of t₀`, MediaWiki Revisions, `imdb_akas`, `fetch_movie_ondemand()`, `snapshot_job.py`. |
| **TV2 — Ha Duc Duong** | ML Data & Feature Engineer | Sở hữu `preparation/`: Multi-source Entity Resolution, Survivorship, Cleaners, Historical Cast/Crew `as-of t₀`, Text Embeddings + PCA, `FeatureTransformer` (`fit`/`transform`) & `FeatureBlock` plugins, cổng chống leakage/skew. |
| **TV3 — Lang Hong Nguyet Anh** | Data Scientist / ML Modeler | Sở hữu `modeling/`: EDA 2015–2025, Temporal Split, Baselines, so sánh đa thuật toán (RF/LGBM/XGB/CatBoost), Ablation Study, Optuna tuning trên `Val 2024`, bàn giao model artifacts lên MLflow. |
| **TV4 — Tran Sy Nguyen** | ML Evaluation, XAI & MLOps Engineer | Sở hữu `evaluation/`: Chuẩn hóa `metrics.py` + Slice Eval + Model Promotion Gate, MLflow Registry, Conformal Prediction (`MAPIE`), SHAP (`explain_single` + global), chấm `Test 2025` độc lập + Error Analysis Top-20, KS-test Drift & Prospective Live Eval. |
| **TV5 — Vu Nhat Minh Duong** | Backend, Frontend & Integration Engineer | Sở hữu `serving/`, `ui/`, `Dockerfile`, `docker-compose.yml`, CI: FastAPI (Mock + `RealPredictionService`), Streamlit UI 3 tab, đóng gói Docker Compose, vận hành 3-Tier CI/CD. |

### 2.3 Môi trường vận hành (Operating Environment)
- **Ngôn ngữ & Quản lý gói:** Python `>= 3.12`, quản lý phụ thuộc xác định bằng `uv` ([pyproject.toml](../pyproject.toml) + `uv.lock`).
- **Cơ sở dữ liệu:** DuckDB `>= 1.0` + Parquet (mặc định cục bộ qua `DATABASE_URL=duckdb:///data/movierating.duckdb`); tương thích chuyển đổi sang PostgreSQL khi chạy Docker Compose Wave 3.
- **Thư viện lõi:** `pydantic>=2.7`, `httpx>=0.27`, `tenacity>=8.3`, `polars>=1.0`, `pandas>=2.2`, `scikit-learn>=1.5`, `lightgbm>=4.3`, `xgboost>=2.1`, `catboost>=1.2`, `optuna>=3.6`, `sentence-transformers>=3.0`, `shap>=0.45`, `mapie>=0.8`, `mlflow>=2.14`, `fastapi>=0.111`, `streamlit>=1.36`.
- **Hạ tầng triển khai & CI:** Container Linux (`python:3.12-slim`) qua Docker Compose (3–4 services: `mlflow`, `api`, `ui`, tùy chọn `postgres`); CI chạy trên GitHub Actions `ubuntu-latest`.

### 2.4 Ràng buộc thiết kế & Pháp lý (Design & Implementation Constraints)
1. **Ràng buộc pháp lý nguồn dữ liệu:** Chỉ sử dụng IMDb Non-Commercial Datasets (`.tsv.gz`) cho mục đích nghiên cứu/phi thương mại và API công cộng hợp lệ của Wikimedia/Wikidata; nghiêm cấm HTML scraping.
2. **Ràng buộc chống rò rỉ thời gian (`as-of t₀`):** Mọi đặc trưng đầu vào `X` bắt buộc chỉ sử dụng thông tin hợp lệ tại hoặc trước `as_of_date`; mọi nguồn `supports_as_of = False` bị chặn mặc định ở tầng Silver (`reconcile_sources(require_as_of=True)`).
3. **Ràng buộc khóa kín tập `Test 2025`:** Không sử dụng `Test 2025` trong quá trình chọn feature, chọn thuật toán hay Optuna tuning; chỉ chấm đúng 1 lần khi đóng băng mô hình.
4. **Ràng buộc đồng nhất đường dẫn đặc trưng:** Quá trình huấn luyện (batch) và phục vụ trực tuyến (single movie) bắt buộc dùng chung một lớp `FeatureTransformer`.

### 2.5 Giả định & Phụ thuộc (Assumptions & Dependencies)
- Các endpoint công cộng (`datasets.imdbws.com`, `query.wikidata.org/sparql`, `en.wikipedia.org/w/api.php`) duy trì cấu trúc giao thức ổn định trong thời gian đồ án `2026–2027`.
- Môi trường chạy local/demo có kết nối Internet khi sử dụng chế độ `on-demand` cho phim mới chưa có trong DB (với phim đã có sẵn trong DB, hệ thống vận hành hoàn toàn offline).
- Khóa `TMDB_API_KEY` (nếu bật `ENABLE_TMDB_FALLBACK=true`) được cấp riêng qua `.env`, không ảnh hưởng khả năng chạy mặc định khi vắng mặt.

---

## 3. Yêu cầu Giao diện Biên (External Interface Requirements)

### 3.1 Giao diện Người dùng (Web UI — TV5)
Ứng dụng Streamlit (`http://localhost:8501`) phải cung cấp 3 tab chức năng:
1. **Tab 1 — Predict New Movie:** Ô nhập `imdb_id` (tùy chọn), `title`, `release_year`, tùy chọn chọn ngày `as_of_date` (`T-7` cho Prospective Eval); nút `Predict Rating`; khu vực hiển thị điểm dự đoán `X.XX / 10`, khoảng tin cậy 80% `[lower, upper]`, `model_version`, `data_source`, danh sách `warnings` nổi bật và biểu đồ thanh ngang màu xanh (`+`) / đỏ (`-`) cho Top-5 `ShapFactor`.
2. **Tab 2 — Analytics (2015–2025):** Tự động đọc và hiển thị bộ biểu đồ EDA (`docs/reports/eda_*.png`), Global SHAP (`docs/reports/shap_summary.png`), bảng so sánh mô hình (`model_comparison.csv`) và bảng Ablation Study (`ablation_study.csv`).
3. **Tab 3 — Live Tracking:** Hiển thị lịch sử từ `GET /predictions/history`, so sánh `y_hat` + `[ci_lower, ci_upper]` với `actual_rating` (khi đã có), đánh dấu trực quan trạng thái điểm thật nằm trong/ngoài khoảng tin cậy.

### 3.2 Giao diện Lập trình Ứng dụng (REST API — TV5)

| Endpoint | Method | Input | Output (`200 OK`) | Mã lỗi chuẩn |
| :--- | :--- | :--- | :--- | :--- |
| `/health` | `GET` | Không | `{"status": "ok", "mode": "mock" \| "production"}` | — |
| `/predict` | `POST` | `PredictRequest` JSON (bắt buộc có `imdb_id` hoặc `title`; tùy chọn `release_year`, `as_of_date`) | `PredictResponse` JSON (`imdb_id`, `title`, `as_of_date`, `predicted_rating ∈ [1, 10]`, `confidence_interval`, `top_factors`, `model_version`, `data_source`, `warnings`) | `422` (payload sai/rỗng), `404` (`MovieNotFoundError`), `503` (model/upstream chưa sẵn sàng, thông điệp JSON thân thiện) |
| `/predictions/history` | `GET` | Query param `limit` (mặc định `50`, nguyên dương) | Danh sách JSON các bản ghi từ bảng `predictions` join `rating_snapshots` mới nhất (nếu có) | `422` (`limit` không hợp lệ) |

### 3.3 Giao diện Dữ liệu & Lưu trữ (Data Contracts)
- **Raw & Bronze DB Contract (7 bảng — [db.py](../src/movierating/storage/db.py)):** `movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `wiki_revisions` (kèm `field_provenance`), `source_enrichment_raw` (`PK (source_name, source_record_id, as_of_date)`, `supports_as_of`), `predictions`.
- **Gold Feature Table Contract ([test_feature_table_contract.py](../tests/contracts/test_feature_table_contract.py)):**
  - `5` cột metadata khóa cố định: `tconst` (`string`, unique), `release_year` (`int64`), `split` (`train|val|test|prospective`), `target_rating` (`float64 ∈ [1.0, 10.0]`), `eval_num_votes` (`int64 >= 100`).
  - `66` cột đặc trưng lõi `as-of t₀` + `19` cột sạch `WikidataExtendedFeatureBlock` + `7` cột sạch `ImdbAkasFeatureBlock` = **`92` đặc trưng** (chế độ mở rộng mặc định hiện tại trên `main`).
- **Model & Serving Artifacts:** `models/pca_model.joblib`, `models/people_history_latest.parquet`, `models/best_model.joblib`, MLflow Model Registry alias `production` + đối tượng Conformal Calibrator & SHAP Explainer đi kèm.

---

## 4. Yêu cầu Chức năng (Functional Requirements)

> Quy ước ưu tiên theo **MoSCoW**: `M` = Must Have (bắt buộc cho bảo vệ), `S` = Should Have (nên hoàn thiện), `C` = Could Have (mở rộng có điều kiện).
> Quy ước trạng thái hiện tại: `Verified` (đã có mã nguồn + test/báo cáo xác nhận trên `main`), `In Progress` (đang triển khai trên nhánh feature), `Planned` (chưa cài đặt — hiện đang là stub).

### 4.1 Phân hệ Thu thập & Lưu trữ Dữ liệu — Data Engineering (TV1)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-DE-01`** | `M` | Hệ thống **PHẢI** khởi tạo và quản lý lược đồ CSDL gồm đủ 7 bảng chuẩn hợp đồng (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `wiki_revisions`, `source_enrichment_raw`, `predictions`) hỗ trợ truy cập qua `DATABASE_URL` (mặc định DuckDB, sẵn sàng chuyển PostgreSQL). | [test_db_contract.py](../tests/contracts/test_db_contract.py) xanh 100%; xác nhận đủ 7 bảng và đủ cột bắt buộc. | `Verified` |
| **`FR-DE-02`** | `M` | Hệ thống **PHẢI** tải dạng streaming và nạp 4 tệp IMDb TSV (`title.basics`, `title.ratings`, `title.principals`, `name.basics`), xử lý chuỗi thiếu `\N`, lọc `titleType='movie'`, `isAdult=0`, `startYear >= 2015`, giữ 4 vai trò chính (`director`, `actor`, `actress`, `writer`), ghi nối tiếp (append-only theo ngày) vào `rating_snapshots` và xuất `data/sample/sample_1000.parquet`. | Nạp thành công `236.029` phim raw (`54.456` phim đạt cohort `>= 100` votes); [test_determinism_idempotency.py](../tests/ml_invariants/test_determinism_idempotency.py) xác nhận idempotent 0 trùng lặp. | `Verified` |
| **`FR-DE-03`** | `M` | Hệ thống **PHẢI** truy vấn batch Wikidata SPARQL (`P345`, `P2130`, `P495`, `P272`) kết hợp MediaWiki Revisions API truyền bắt buộc `rvdir=older` và `rvstart=<as_of_date>T23:59:59Z` để trích xuất `Infobox film` và đoạn mở đầu (`plot_summary`) đúng mốc `t₀`, có cơ chế checkpoint/resume qua DB và xuất báo cáo `docs/reports/acquisition_stats.json`. | [test_anti_leakage.py](../tests/ml_invariants/test_anti_leakage.py) (`[LEAK-01]`) + [acquisition_stats.json](./reports/acquisition_stats.json) (`6.007` bản ghi, `89.93%` có pre-release revision, `0` HTTP errors). | `Verified` |
| **`FR-DE-04`** | `M` | Hệ thống **PHẢI** hỗ trợ thu thập đa nguồn tầng Bronze qua `SourceRegistry` với cờ `supports_as_of`, checkpoint riêng từng `source_name` và cách ly lỗi HTTP per-source theo ADR-0001; bao gồm tối thiểu 2 nguồn mở rộng: `imdb_akas` (`supports_as_of=False`) và `wikidata_extended` (`MIN(P577)`, `P179`, `P364`, `P2130`, `P495`, `P272`, `P750`, `supports_as_of=True`). | `imdb_akas` (`235.958` dòng) và `wikidata_extended` phủ **100%** cohort (`54.456/54.456` phim, `0` lỗi HTTP trong [wikidata_extended_stats.json](./reports/wikidata_extended_stats.json)); [test_imdb_akas_extension.py](../tests/unit/test_imdb_akas_extension.py) & [test_wikidata_extended.py](../tests/unit/test_wikidata_extended.py) xanh. | `Verified` |
| **`FR-DE-05`** | `M` | Hệ thống **PHẢI** cung cấp hàm `fetch_movie_ondemand(imdb_id, title, release_year, as_of_date)` tra cứu cache DB trước, nếu thiếu thì truy vấn live Wikidata/Wikipedia (có tùy chọn TMDB fallback khi `ENABLE_TMDB_FALLBACK=true` kèm gắn rõ `data_source` và `supports_as_of=False`), hỗ trợ truyền `as_of_date` động (`t₀=0` hoặc `T-7`) và ném `MovieNotFoundError` khi không tìm thấy phim. | [test_ingestion_connectors.py](../tests/unit/test_ingestion_connectors.py) xanh; tích hợp thực tế thông suốt với `RealPredictionService` (Wave 2/3). | `Verified` *(Unit)* / `Pending E2E` |
| **`FR-DE-06`** | `M` | Hệ thống **PHẢI** cung cấp tác vụ định kỳ `run_rating_snapshot_job()` ([snapshot_job.py](../src/movierating/ingestion/snapshot_job.py)) tải lại `title.ratings.tsv.gz` mới nhất và ghi thêm snapshot theo ngày hiện tại vào `rating_snapshots` cho tất cả `tconst` đã xuất hiện trong bảng `predictions`. | Đã cài đặt CLI + logic trong `snapshot_job.py`; cần chạy nghiệm thu định kỳ trên 10–20 phim thực tế cùng TV4 ở Wave 3. | `Verified` *(Code)* / `Planned` *(Live Run)* |

---

### 4.2 Phân hệ Tiền xử lý & Kỹ nghệ Đặc trưng — Data Preparation & Features (TV2)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-DP-01`** | `M` | Hệ thống **PHẢI** thực hiện Entity Resolution 2 tầng (Tầng 1: khớp chính xác `tconst`; Tầng 2: fallback `rapidfuzz.fuzz.token_sort_ratio >= 92` với chênh lệch năm `<= ±1`) và hợp nhất đa nguồn `reconcile_sources(require_as_of=True)` theo thứ tự ưu tiên `FIELD_SURVIVORSHIP_PRIORITY`, bảo toàn `field_provenance`, xuất mẫu kiểm tra `fuzzy_audit_sample.csv` và báo cáo `data_funnel.json`. | [test_matching_logic.py](../tests/unit/test_matching_logic.py), [test_anti_leakage.py](../tests/ml_invariants/test_anti_leakage.py) và [data_funnel.json](./reports/data_funnel.json). | `Verified` |
| **`FR-DP-02`** | `M` | Hệ thống **PHẢI** làm sạch và chuẩn hóa đặc trưng tĩnh: chuẩn hóa tiêu đề, lọc `runtime_minutes ∈ [30, 360]` (ngoài biên đưa về `NaN`), quy đổi đa tiền tệ ngân sách về `budget_usd`, sinh `log_budget_usd` + cờ `is_budget_missing`, và mã hóa multi-hot 26 thể loại IMDb + nhóm quốc gia phổ biến. | [test_cleaners.py](../tests/unit/test_cleaners.py) & [test_dirty_edge_resilience.py](../tests/ml_invariants/test_dirty_edge_resilience.py) xanh 100%. | `Verified` |
| **`FR-DP-03`** | `M` | Hệ thống **PHẢI** tính đặc trưng lịch sử đạo diễn (`director_prev_movies_count`, `director_prev_avg_rating`, `is_debut_director`) và top-3 diễn viên (`cast_top3_prev_movies_sum`, `cast_top3_prev_avg_rating`, `is_debut_cast`) **nghiêm ngặt `as-of t₀`** (chỉ xét các phim khác có thời điểm phát hành nhỏ hơn nghiêm ngặt và `num_votes >= MIN_NUM_VOTES`), giữ `NaN` (không `fillna(0)`) cho nghệ sĩ ra mắt lần đầu. | [test_history_and_cohort.py](../tests/unit/test_history_and_cohort.py) & `[LEAK-02]`/`[AC-01]` trong [test_anti_leakage.py](../tests/ml_invariants/test_anti_leakage.py) xanh 100%. | `Verified` |
| **`FR-DP-04`** | `M` | Hệ thống **PHẢI** lọc cohort hợp lệ (`num_votes >= MIN_NUM_VOTES = 100`), gán split thời gian rời rạc (`train <= 2023`, `val == 2024`, `test == 2025`, `prospective >= 2026`), và fail-closed khi phát hiện `tconst` trùng lặp, thiếu `release_year`, hoặc tồn tại bất kỳ cột nào thuộc `FORBIDDEN_LEAKAGE_COLUMNS` / `eval_num_votes` trong ma trận `X`. | [test_feature_table_contract.py](../tests/contracts/test_feature_table_contract.py) xanh 100% (`54.456` phim: `42.654` train / `5.056` val / `4.278` test / `2.468` prospective). | `Verified` |
| **`FR-DP-05`** | `M` | Hệ thống **PHẢI** mã hóa `plot_summary` (fallback `"<primary_title> - <genres>"` khi thiếu) bằng `sentence-transformers` (`all-MiniLM-L6-v2`) và nén xuống `16` chiều bằng `PCA` **chỉ fit trên `train <= 2023`**, lưu `models/pca_model.joblib` và bảo đảm đầu ra `plot_emb_0..15` hữu hạn 100%. | `[AC-01][Test2025-PCA-Lockout]` & `[AC-03][Joblib-Parity]` xanh 100%. | `Verified` |
| **`FR-DP-06`** | `M` | Hệ thống **PHẢI** đóng gói toàn bộ luồng biến đổi vào lớp `FeatureTransformer` theo giao diện sklearn (`fit`, `transform`, `fit_transform`, `transform_single_movie`), hỗ trợ gắn plugin theo `FeatureBlock` Protocol (`WikidataExtendedFeatureBlock` 19 cột sạch mặc định `include_distributor_features=False`; `ImdbAkasFeatureBlock` 7 cột sạch mặc định `include_count_features=False`), xuất `feature_table.parquet` (92 cột) và cung cấp tra cứu `people_history` đánh chỉ mục trong RAM (`PeopleHistoryIndex` + `people_history_index.joblib`) cho tầng Serving. | Batch & single parity đã xác minh (`max |ΔX| = 8.88e-16` trên 92 cột). `PeopleHistoryIndex` + fast-path `FeatureBlock` hạ `transform_single_movie()` thực tế (`1.79M` dòng + `all-MiniLM-L6-v2` CPU) từ `1.187 ms` xuống `65.9 ms` (`PeopleHistoryIndex.lookup = 0.08 ms`, logic TV2 ngoài PyTorch `~15 ms`). | `Verified` |

---

### 4.3 Phân hệ Phân tích Khám phá & Mô hình hóa — EDA & Modeling (TV3)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-ML-01`** | `M` | Hệ thống **PHẢI** chạy pipeline EDA tự động ([eda.py](../src/movierating/modeling/eda.py)) trên dữ liệu phim 2015–2025 và xuất tối thiểu 4 biểu đồ PNG chuẩn hóa vào `docs/reports/eda_*.png`: (1) Phân bố `averageRating` nhóm `num_votes >= 100` vs `< 100` (chứng minh định lượng ngưỡng lọc `100`), (2) Điểm trung bình theo 26 thể loại, (3) Xu hướng điểm theo năm 2015–2025, (4) Ma trận tương quan các biến hợp lệ tại `t₀`. | Sinh đủ 4 tệp `docs/reports/eda_*.png` không lỗi, sẵn sàng hiển thị trên Tab 2 Streamlit và đưa vào slide báo cáo. | `Planned` |
| **`FR-ML-02`** | `M` | Hệ thống **PHẢI** cung cấp hàm chia tập thời gian `split_by_year()` và tối thiểu 3 mô hình mốc sàn (Baseline): `GenreMeanBaseline` (dự đoán bằng trung bình thể loại chính trên `train`), `RandomForestBaseline` (kèm `SimpleImputer`), và `BasicLGBM` (chỉ dùng metadata IMDb cơ bản). | Gỡ `xfail` ở `test_temporal_split_strictly_ordered` và `test_lgbm_beats_mean_baseline_on_synthetic_data`; bổ sung unit tests cho `GenreMeanBaseline` và `RandomForestBaseline`. | `Planned` |
| **`FR-ML-03`** | `M` | Hệ thống **PHẢI** huấn luyện và so sánh có hệ thống ít nhất 4 họ mô hình (`RandomForestRegressor`, `LGBMRegressor`, `XGBRegressor`, `CatBoostRegressor`) cùng `GenreMeanBaseline` trên tập `Val 2024` sử dụng `compute_regression_metrics()` từ TV4, hỗ trợ thí nghiệm phụ `use_vote_weights=True` (`sample_weight = log1p(eval_num_votes)` ngoài ma trận `X`), log toàn bộ run lên MLflow và xuất `docs/reports/model_comparison.csv`. | `model_comparison.csv` có đủ các cột (`model`, `val_mae`, `val_rmse`, `val_r2`, `within_0_5_pct`, `within_1_0_pct`, `train_time_s`); toàn bộ run hiển thị trên MLflow UI; tuyệt đối không dùng `Test 2025`. | `Planned` |
| **`FR-ML-04`** | `M` | Hệ thống **PHẢI** thực thi Ablation Study có cấu trúc ([ablation.py](../src/movierating/modeling/ablation.py)) đo mức đóng góp định lượng của từng khối đặc trưng trên `Val 2024`: Config A (IMDb cơ bản) $\rightarrow$ Config B (+Lịch sử Cast/Crew `as-of t₀`) $\rightarrow$ Config C (+Budget, Country, Studio) $\rightarrow$ Config D (+Plot Embeddings PCA) $\rightarrow$ Config E (+Clean `WikidataExtended` & `ImdbAkas` 92 cột; kèm lưu ý thay thế cột `release_month` lỗi bằng `wd_release_month` `P577`), xuất `docs/reports/ablation_study.csv`. | `ablation_study.csv` đầy đủ, minh chứng rõ mức giảm `MAE` qua từng khối và có thể tái chạy Config C nếu kích hoạt TMDB fallback. | `Planned` |
| **`FR-ML-05`** | `M` | Hệ thống **PHẢI** tối ưu siêu tham số bằng `Optuna` (`>= 30` trials) cho họ mô hình tốt nhất **chỉ tối ưu trên `Val 2024`**, sau khi đóng băng siêu tham số thì lưu artifact bản `Train`-fitted (phục vụ hiệu chỉnh Conformal không overfit của TV4 trên `Val 2024`) và bản full `Train + Val (<= 2024)` nếu cần, xuất `models/best_model.joblib` và log lên MLflow. | `tune.py` tái lập được theo seed, artifact nạp lại bằng `joblib.load()` khớp dự đoán `atol=1e-12`, bàn giao đủ artifact cho TV4. | `Planned` |

---

### 4.4 Phân hệ Kiểm định Độc lập, Giải thích AI & MLOps — Eval, XAI & MLOps (TV4)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-EV-01`** | `M` | Hệ thống **PHẢI** cung cấp thư viện đánh giá thống nhất ([metrics.py](../src/movierating/evaluation/metrics.py)) gồm: `compute_regression_metrics()` (`mae`, `rmse`, `r2`, `within_0_5_pct`, `within_1_0_pct`), hàm cổng kiểm duyệt `should_promote_model(val_mae, baseline_mae, min_improvement=0.05)` và hàm phân rã lát cắt `evaluate_by_slices()` theo `genre`, `release_year`, `is_budget_missing`, tầng `eval_num_votes` (`100–999` vs `>= 1000`), `is_debut_director`, và `is_wd_ext_missing`. | Gỡ `xfail` và vượt qua [test_metrics_and_gate.py](../tests/unit/test_metrics_and_gate.py) + bổ sung unit test cho `evaluate_by_slices()` (cập nhật tham số mặc định `votes_col="eval_num_votes"` khớp Gold Contract). **Ưu tiên Wave 1 để mở khóa cho TV3 import.** | `Planned` *(Priority 1)* |
| **`FR-EV-02`** | `M` | Hệ thống **PHẢI** quản trị thí nghiệm và phiên bản mô hình qua MLflow ([registry.py](../src/movierating/evaluation/registry.py)): `setup_mlflow()`, `log_model_run()` ghi nhận params/metrics/artifacts, và `promote_to_production()` thực thi Model Promotion Gate — chỉ gán alias `production` khi `should_promote_model()` trả `True` và mô hình vượt qua kiểm tra anti-leakage. | Unit test kiểm chứng từ chối promote khi cải thiện `< 5%` và chấp nhận khi `>= 5%`; TV5 load thành công model alias `production` từ MLflow. **Ưu tiên Wave 1 cùng `FR-EV-01`.** | `Planned` *(Priority 1)* |
| **`FR-EV-03`** | `M` | Hệ thống **PHẢI** xây dựng bộ lượng hóa độ bất định bằng Conformal Prediction ([conformal.py](../src/movierating/evaluation/conformal.py)): `fit_conformal_regressor()` hiệu chỉnh trên `Val 2024` (dùng mô hình chỉ fit trên `Train <= 2023` để tránh overfitting phần dư) với mức ý nghĩa `alpha = 0.20` (độ bao phủ mục tiêu `80%`), và `predict_with_interval()` trả về `(y_hat, ci_lower, ci_upper)` được giới hạn hợp lệ trong `[1.0, 10.0]`. | Unit test xác nhận `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; báo cáo Empirical Coverage và Mean CI Width trên `Test 2025` thỏa `NFR-ML-04`. | `Planned` |
| **`FR-EV-04`** | `M` | Hệ thống **PHẢI** cung cấp giải thích SHAP toàn cục và cục bộ ([xai.py](../src/movierating/evaluation/xai.py)): `build_explainer()` dùng `shap.TreeExplainer`, `explain_single(explainer, X_single_row, top_k=5)` trả về đúng danh sách dict khớp schema `ShapFactor` sắp xếp theo `abs(shap_impact)` giảm dần, và xuất biểu đồ toàn cục `docs/reports/shap_summary.png` trên `Test 2025`. | Gỡ `xfail` và vượt qua `test_shap_explain_single_matches_prediction` trong [test_behavioral_smoke.py](../tests/ml_invariants/test_behavioral_smoke.py); xuất `docs/reports/shap_summary.png`. | `Planned` |
| **`FR-EV-05`** | `M` | Hệ thống **PHẢI** thực thi chấm điểm độc lập **1 lần duy nhất** trên tập khóa `Test 2025`, chạy **Proxy Leakage Audit** (`corr_with_log_votes` trên tập Train theo ADR-0001) khi nghiệm thu nguồn đặc trưng mới, và xuất báo cáo **Top-20 Error Analysis** ([error_analysis.py](../src/movierating/evaluation/error_analysis.py)) kèm phân loại nguyên nhân (review-bomb, phim indie thiếu budget, đạo diễn mới, thiếu thông tin Wikidata) gửi phản hồi cho TV2/TV3. | Xuất tệp `docs/reports/test_2025_evaluation.json` (hoặc `.md`) + `docs/reports/top20_errors_test2025.csv` kèm nhận định định tính cho slide bảo vệ. | `Planned` |
| **`FR-EV-06`** | `M` | Hệ thống **PHẢI** thực hiện **Prospective Live Evaluation** ([prospective.py](../src/movierating/evaluation/prospective.py)) trên `10–20` phim mới cuối năm `2026` (kết hợp cả `t₀ = 0` và `T-7`), đối chiếu bảng `predictions` với `rating_snapshots` (khi `num_votes >= 100`) để xuất bảng *Predicted vs. Actual* + *Live Coverage*; đồng thời thực hiện **Data Drift Monitoring** ([drift.py](../src/movierating/evaluation/drift.py)) bằng `scipy.stats.ks_2samp` trên các biến số trọng yếu giữa `Train (<=2023)` và `Test/Live (2025–2026+)`. | Unit tests khớp tính tay cho `evaluate_prospective_predictions()` và `compute_feature_drift()`; xuất báo cáo `docs/reports/prospective_eval_2026.csv` và `docs/reports/drift_report.json` ở Wave 3. | `Planned` |

---

### 4.5 Phân hệ API, Giao diện Web & Tích hợp Hệ thống — Serving, UI & Ops (TV5)

| Mã YC | Ưu tiên | Đặc tả Yêu cầu Chức năng | Tiêu chí Nghiệm thu & Bằng chứng | Trạng thái |
| :--- | :---: | :--- | :--- | :---: |
| **`FR-SV-01`** | `M` | Hệ thống **PHẢI** cung cấp REST API bằng FastAPI ([api.py](../src/movierating/serving/api.py)) triển khai đúng Prediction API Contract (`/health`, `POST /predict`, `GET /predictions/history`), kiểm tra đầu vào bằng Pydantic v2 (`422` khi thiếu cả `imdb_id` lẫn `title`), chuyển đổi `MovieNotFoundError` thành HTTP `404` kèm thông điệp rõ ràng, và không trả về stacktrace `500` trần trụi. | [test_api_contracts.py](../tests/contracts/test_api_contracts.py) xanh 100% (bao gồm test `404` đã bổ sung trên nhánh `origin/feat/tv5-api-ui-integration`). | `Verified` *(Mock)* / `In Progress` *(404 PR)* |
| **`FR-SV-02`** | `M` | Hệ thống **PHẢI** hỗ trợ chuyển đổi linh hoạt giữa `MockPredictionService` (`USE_MOCK=true`) và `RealPredictionService` (`USE_MOCK=false`) trong [service.py](../src/movierating/serving/service.py). `RealPredictionService` phải thực hiện chuỗi 5 bước End-to-End có đo thời gian từng chặng: (1) `TV1.fetch_movie_ondemand` (truyền `as_of_date`), (2) `TV2.FeatureTransformer.transform_single_movie` + gắn `warnings` minh bạch khi thiếu budget/đạo diễn mới/dùng fallback, (3) `TV4` MLflow `Production` model + `predict_with_interval`, (4) `TV4.explain_single` Top-5 SHAP, (5) ghi bản ghi vào bảng `predictions` và truy vấn `get_history()` join `rating_snapshots`. | Integration test End-to-End chạy xanh trên 3 kịch bản demo (phim có trong DB, phim mới on-demand, phim thiếu budget); ghi và đọc lại đúng từ bảng `predictions`. | `Planned` *(Wave 2/3)* |
| **`FR-SV-03`** | `M` | Hệ thống **PHẢI** cung cấp giao diện Streamlit 3 tab ([ui/app.py](../ui/app.py)): (1) *Predict New Movie* với thẻ điểm dự đoán, CI 80%, `data_source`, `model_version`, `warnings` và biểu đồ thanh ngang SHAP màu xanh/đỏ; (2) *Analytics (2015–2025)* tự động hiển thị ảnh `eda_*.png`, `shap_summary.png` và bảng CSV từ TV3/TV4; (3) *Live Tracking* đọc `GET /predictions/history` và tô màu trạng thái trúng/trượt khoảng tin cậy. | Nhánh `origin/feat/tv5-api-ui-integration` đã nâng cấp UI Mock Wave 1; hoàn thiện nối dữ liệu thật Tab 1–3 và kịch bản demo 3 phim dự phòng ở Wave 2/3. | `In Progress` |
| **`FR-SV-04`** | `M` | Hệ thống **PHẢI** đóng gói toàn bộ dịch vụ (`mlflow`, `api`, `ui`, tùy chọn `postgres`) qua [Dockerfile](../Dockerfile) và [docker-compose.yml](../docker-compose.yml) khởi chạy bằng 1 lệnh `docker compose up --build`, đồng thời duy trì [ci.yml](../.github/workflows/ci.yml) chạy 3-Tier Pipeline Gate tự động trên mọi PR vào `main`. | `docker compose up --build` khởi chạy không lỗi, `/health` trả `200`, UI gọi được API qua mạng nội bộ container; GitHub Actions CI xanh 100% trên mọi PR. | `In Progress` *(CI Verified, Docker Wave 3 Pending)* |

---

## 5. Yêu cầu Phi Chức năng (Non-Functional Requirements)

> Mọi NFR dưới đây đều được thiết kế theo chuẩn **SMART** (đo đạc được bằng chỉ số cụ thể và có phương thức kiểm chứng rõ ràng).

### 5.1 Chất lượng Mô hình & Tính Nghiêm ngặt Khoa học ML (ML Quality & Scientific Rigor)

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-ML-01`** | **Hiệu năng dự đoán & Model Gate** | Mô hình `Production` **PHẢI** giảm `Val 2024 MAE` tối thiểu **`>= 5.0%`** so với `GenreMeanBaseline`. Mục tiêu kỹ thuật sau tuning đa họ mô hình (so với mốc LGBM 92 cột hiện có `MAE = 0.7819`, `RMSE = 1.0521`, `R² = 0.4440`): phấn đấu đạt **`Val 2024 MAE <= 0.775`** và **`within_1_0_pct >= 72.5%`** (không đánh đổi bằng leakage). | TV3, TV4 | `model_comparison.csv`, `should_promote_model()`, `test_2025_evaluation.json` |
| **`NFR-ML-02`** | **Chống rò rỉ dữ liệu tuyệt đối** | **0** cột thuộc `FORBIDDEN_LEAKAGE_COLUMNS` hoặc `eval_num_votes` trong ma trận `X`; biến đổi nhãn năm `2025` gây sai khác đúng **`0.0`** lên đặc trưng lịch sử và PCA các năm trước; `reconcile_sources(require_as_of=True)` loại 100% bản ghi `supports_as_of = False`; tập `Test 2025` chấm đúng **1 lần duy nhất**. | TV1, TV2, TV3, TV4 | `tests/ml_invariants/test_anti_leakage.py`, `test_feature_table_contract.py` |
| **`NFR-ML-03`** | **Kiểm soát Proxy Leakage** | Mọi `FeatureBlock` mới theo ADR-0001 phải được kiểm toán `corr_with_log_votes` trên tập Train. Các biến mang rủi ro proxy độ nổi tiếng hậu phát hành (vd `akas_count` có `r = 0.765`, `wd_num_distributors` có `r = 0.532–0.661`) phải bị khóa mặc định (`False`) theo nguyên tắc **fail-closed**. | TV2, TV4 | `ablation_wikidata_extended_val2024.json`, `test_imdb_akas_extension.py`, `test_wikidata_extended.py` |
| **`NFR-ML-04`** | **Độ chuẩn xác Khoảng tin cậy (Conformal)** | 100% dự đoán thỏa `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`. Trên `Test 2025`, độ bao phủ thực nghiệm (**Empirical Coverage**) cho mục tiêu `80%` (`alpha = 0.20`) phải đạt trong khoảng **`[75.0%, 85.0%]`** với độ rộng trung bình `mean_ci_width <= 2.60` điểm IMDb (mốc tham chiếu Val 2024 hiện tại: coverage `80.54%`, width `2.47`). | TV4 | `conformal.py` unit tests + báo cáo `Test 2025` |
| **`NFR-ML-05`** | **Tính nhất quán toán học SHAP** | Sai số cộng tính của `TreeExplainer` phải thỏa `|expected_value + sum(all_shap_values) - model.predict(row)| <= 1e-3` (thực đo hiện tại `2.31e-14`), và `explain_single()` trả về đúng `top_k` phần tử sắp xếp giảm dần theo `|shap_impact|`. | TV4 | `test_shap_explain_single_matches_prediction` |
| **`NFR-ML-06`** | **Train-Serving Skew Parity** | Mặt nạ `NaN`, thứ tự cột và `dtype` giữa batch và single inference phải khớp **100%**. Sai số số học tối đa thỏa `max |ΔX| < 1e-12` trên toàn bộ đặc trưng xác định (và `< 1e-6` khi sử dụng mạng neural `float32` `all-MiniLM-L6-v2` trên CPU để dung sai nhiễu dấu phẩy động giữa batch vs single tensor). | TV2, TV5 | `tests/ml_invariants/test_train_serving_skew.py` + `ablation_wikidata_extended_val2024.json` |
| **`NFR-ML-07`** | **Minh bạch theo Lát cắt (Slice Fairness)** | Mọi báo cáo đánh giá cuối cùng bắt buộc tách bạch sai số theo tối thiểu 4 cặp lát cắt: `votes 100–999` vs `>= 1000`, `has_budget` vs `missing_budget`, `debut_director` vs `veteran_director`, và `has_wd_ext` vs `missing_wd_ext`. | TV4 | `evaluate_by_slices()` + báo cáo `Test 2025` |

### 5.2 Hiệu năng & Độ trễ (Performance & Efficiency)

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-PF-01`** | **Độ trễ dự đoán phim có sẵn (Cached)** | `POST /predict` với phim đã có trong DB hoàn tất end-to-end trong **`<= 500 ms` (p95)**. Riêng `transform_single_movie()` sau khi nạp trước chỉ mục `people_history` dạng dict theo `nconst` trong RAM phải đạt **`< 60 ms`** (benchmark synthetic hiện tại `28.2 ms`, mục tiêu smoke test `< 200 ms`). | TV2, TV5 | Benchmark API + `[SMOKE-03]` trong `test_behavioral_smoke.py` |
| **`NFR-PF-02`** | **Độ trễ dự đoán phim mới (On-demand)** | `POST /predict` với phim mới chưa có trong DB hoàn tất end-to-end trong **`<= 15 s`** (timeout HTTP mỗi nguồn ngoài `<= 8 s`, timeout gọi API từ Streamlit `<= 30 s`). | TV1, TV5 | Demo live đo thời gian từng bước log ở `RealPredictionService` |
| **`NFR-PF-03`** | **Thông lượng Batch & Single-Pass** | Biến đổi batch `2.000` phim hoàn tất trong **`< 3.0 s`** (thực đo hiện tại `0.43 s`); `fit_transform()` chỉ gọi `encoder.encode()` đúng **1 lần duy nhất** (`call_count == 1`); rebuild toàn bộ `54.456` phim hoàn tất trong **`< 10 phút`** trên CPU. | TV2 | `eval_refactor_scorecard.py` + `test_train_serving_skew.py` |
| **`NFR-PF-04`** | **Tài nguyên RAM & Caching mô hình** | FastAPI nạp sẵn model MLflow, Conformal calibrator, SHAP explainer, PCA, `all-MiniLM-L6-v2` và chỉ mục `people_history` **1 lần duy nhất khi khởi động** (không đọc lại từ ổ đĩa trên từng request). Tổng RAM cụm Docker Compose vận hành ổn định trong giới hạn **`<= 4 GB`**. | TV5, TV2, TV4 | Kiểm tra `docker stats` & log startup FastAPI |

### 5.3 Độ tin cậy, Chịu lỗi & Toàn vẹn Dữ liệu (Reliability & Resilience)

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-RL-01`** | **Idempotency & Resumability** | Chạy lặp lại bất kỳ job nạp dữ liệu nào (`imdb_tsv`, `batch_runner`, `wikidata_extended`, `snapshot_job`) với cùng dữ liệu tạo **0 bản ghi trùng lặp**; ngắt giữa chừng vẫn tiếp tục (resume) từ checkpoint từng nguồn mà không crawl lại; tỷ lệ lỗi HTTP sau retry backoff `<= 1%` (thực đo hiện tại `0%` trên `54.456` phim). | TV1 | `test_determinism_idempotency.py`, `wikidata_extended_stats.json` |
| **`NFR-RL-02`** | **Cách ly lỗi & Suy giảm duyên dáng** | Lỗi mạng/HTTP `429`/`5xx`/timeout ở 1 nguồn không làm gãy nguồn khác (`errors_by_source` tách bạch) và không trả về `HTTP 500` trần trụi trên giao diện. Khi thiếu `budget`, `plot_summary` hoặc đạo diễn mới, hệ thống vẫn dự đoán hợp lệ và trả cảnh báo cụ thể trong `PredictResponse.warnings`. | TV1, TV2, TV5 | `test_ingestion_connectors.py`, `test_api_contracts.py` |
| **`NFR-RL-03`** | **Chống chịu dữ liệu bẩn (Dirty Data)** | Ma trận đặc trưng `X` chứa **0 giá trị `+Inf/-Inf`**; pipeline không crash trước `runtime` âm/cực đại, JSON hỏng, ký tự Unicode/emoji, tiền tệ lạ hoặc bản ghi thiếu 100% metadata tùy chọn. | TV2 | `tests/ml_invariants/test_dirty_edge_resilience.py` |
| **`NFR-RL-04`** | **Tính tái lập (Reproducibility)** | Cố định seed (`random_state = 42`) trên toàn bộ quá trình tách mẫu, PCA, huấn luyện và Optuna; đầu ra batch bất biến theo thứ tự dòng đầu vào; tuần tự hóa `joblib` khớp nguyên bản (`atol = 1e-12`). | TV2, TV3, TV4 | `test_determinism_idempotency.py` + `[SMOKE-01]` |

### 5.4 Khả năng Bảo trì, Mở rộng & Chất lượng Mã nguồn (Maintainability)

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-MT-01`** | **Mở rộng theo Open/Closed (ADR-0001)** | Bổ sung nguồn dữ liệu thứ $N+1$ chỉ cần viết 1 connector triển khai `SingleMovieSource`/`BatchMovieSource` và 1 plugin `FeatureBlock` với **Blast Radius `<= 1` file cấu hình**, không sửa mã nguồn lõi `pipeline.py` và `transformer.py`. | TV1, TV2 | `[ADR-0001][OCP-FeatureBlock]` trong `test_train_serving_skew.py` |
| **`NFR-MT-02`** | **Chuẩn mã nguồn & Độ phức tạp** | `uv run ruff check .` và `uv run ruff format --check` đạt **0 lỗi**; chỉ số độ phức tạp vòng lặp McCabe **`C901 <= 10`** (`0` cảnh báo trên toàn bộ mã nguồn production — TV1 & TV2 đã đạt `0`). | Cả 5 TV | CI Gate 1 + `scripts/eval_refactor_scorecard.py` |
| **`NFR-MT-03`** | **Cổng Kiểm định 3 tầng (3-Tier CI Gate)** | 100% PR hợp nhất vào `main` bắt buộc vượt qua 3 tầng trên GitHub Actions (Lint/Format $\rightarrow$ Unit & Contracts $\rightarrow$ ML Invariants & Smoke). Nghiêm cấm `@pytest.mark.skip`; trước khi đóng dự án (Wave 3), số test `xfail` phải về **`0`**. | Cả 5 TV (TV5 vận hành CI) | `.github/workflows/ci.yml` |

### 5.5 Bảo mật, Quyền riêng tư & Tuân thủ Pháp lý (Security & Compliance)

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-SC-01`** | **Quản lý Bí mật (Zero Hardcoded Secrets)** | 0 khóa API, mật khẩu DB hoặc token được lưu cứng trong mã nguồn hay lịch sử Git; mọi thông tin nhạy cảm nạp từ `.env` (đã liệt kê trong `.gitignore`) thông qua `pydantic-settings`. | Cả 5 TV | Kiểm tra `.gitignore`, `.env.example`, code review PR |
| **`NFR-SC-02`** | **Kiểm tra đầu vào & Truy vấn an toàn** | 100% request HTTP đi qua kiểm định schema Pydantic v2 (`PredictRequest`); 100% truy vấn DB có tham số người dùng phải dùng parameterized query (`?`), không ghép chuỗi SQL thô. | TV1, TV5 | Code review + `test_api_contracts.py` |
| **`NFR-SC-03`** | **Tuân thủ Điều khoản API** | Mọi request tới Wikimedia/Wikidata phải gắn header `User-Agent` định danh hợp lệ (`settings.WIKIDATA_USER_AGENT`), tôn trọng độ trễ giãn cách (`>= 1.0–1.5 s/batch`) và retry backoff khi gặp HTTP `429`. | TV1 | `test_ingestion_connectors.py`, `[LEAK-01]` |

### 5.6 Tính Di động & Khả năng Quan sát (Portability & Observability)

| Mã NFR | Thuộc tính | Tiêu chí định lượng bắt buộc | Chủ trì | Cách kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| **`NFR-PO-01`** | **Triển khai đa nền tảng 1 lệnh** | Chạy đồng nhất trên Windows, macOS và Linux qua `uv sync` (môi trường phát triển) và `docker compose up --build` (triển khai tích hợp), không phụ thuộc đường dẫn tuyệt đối cục bộ. | TV5 | Chạy kiểm chứng chéo trên máy tối thiểu 2 thành viên khác nhau |
| **`NFR-OB-01`** | **Truy vết & Nhật ký vận hành** | Mỗi dự đoán trực tuyến đều lưu đủ `(prediction_id, tconst, model_version, predicted_at, as_of_date, y_hat, ci_lower, ci_upper, explanation_json, data_source)` vào bảng `predictions`; API ghi log độ trễ từng chặng (`fetch_ms`, `transform_ms`, `infer_shap_ms`); mọi mô hình huấn luyện có nhật ký đầy đủ trên MLflow. | TV4, TV5 | Truy vấn bảng `predictions` + MLflow UI + API logs |

---

## 6. Ma trận Truy vết Yêu cầu & Cân bằng Phân công 5 Thành viên (RTM)

| Thành viên | Yêu cầu Chức năng (FR) | Yêu cầu Phi chức năng chủ trì (NFR) | Thư mục / File chính | Cổng Kiểm chứng | Tiến độ hiện tại (`2026-12-06`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TV1** *(Data Eng)* | `FR-DE-01` .. `FR-DE-06` (6 FRs) | `NFR-ML-02`, `NFR-PF-02`, `NFR-RL-01`, `NFR-RL-02`, `NFR-MT-01`, `NFR-SC-02`, `NFR-SC-03` | `storage/db.py`, `ingestion/*`, `config.py` | `test_db_contract.py`, `test_ingestion_connectors.py`, `test_imdb_akas_extension.py`, `test_wikidata_extended.py` | **~92% hoàn thành** *(54.456 phim full backfill, 0 C901; còn chạy live `snapshot_job` Wave 3)* |
| **TV2** *(Data Prep & Features)* | `FR-DP-01` .. `FR-DP-06` (6 FRs) | `NFR-ML-02`, `NFR-ML-03`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-03`, `NFR-RL-03`, `NFR-RL-04`, `NFR-MT-01` | `preparation/*` (8 modules) | `test_cleaners.py`, `test_matching_logic.py`, `test_history_and_cohort.py`, `test_feature_table_contract.py`, `tests/ml_invariants/*` | **100% hoàn thành (6/6 FRs Verified)** *(92 features sạch, `0` C901, `PeopleHistoryIndex` RAM `0.08 ms` / tổng transform `~66 ms` gồm PyTorch CPU)* |
| **TV3** *(EDA & Modeling)* | `FR-ML-01` .. `FR-ML-05` (5 FRs) | `NFR-ML-01`, `NFR-ML-02`, `NFR-RL-04`, `NFR-MT-02`, `NFR-MT-03` | `modeling/*` (5 modules) | `test_behavioral_smoke.py` + unit tests mới trong `tests/unit/`, `model_comparison.csv`, `ablation_study.csv` | **0% merged** *(Sẵn sàng triển khai ngay trên `feature_table.parquet` 92 cột)* |
| **TV4** *(Eval, XAI & MLOps)* | `FR-EV-01` .. `FR-EV-06` (6 FRs) | `NFR-ML-01`, `NFR-ML-02`, `NFR-ML-03`, `NFR-ML-04`, `NFR-ML-05`, `NFR-ML-07`, `NFR-RL-04`, `NFR-OB-01` | `evaluation/*` (7 modules) | `test_metrics_and_gate.py`, `test_behavioral_smoke.py` + unit tests MAPIE/Registry/Drift/Prospective | **0% merged** *(Cần mở PR Wave 1 cho `metrics.py` + `registry.py` đầu tiên để unblock TV3)* |
| **TV5** *(API, UI & Ops)* | `FR-SV-01` .. `FR-SV-04` (4 FRs) | `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-02`, `NFR-PF-04`, `NFR-RL-02`, `NFR-MT-03`, `NFR-SC-02`, `NFR-PO-01`, `NFR-OB-01` | `serving/*`, `ui/app.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `test_api_contracts.py`, E2E Integration test, `docker compose up --build`, GitHub Actions CI | **~40% hoàn thành** *(Mock API + CI 3 tầng xong; nhánh `feat/tv5-api-ui-integration` đã có UI Wave 1 + test 404; chờ TV3/TV4 để nối `RealPredictionService`)* |

---

## 7. Kế hoạch Nghiệm thu theo Cổng Phát hành (Release & Verification Gates)

Để đảm bảo tiến độ đồ án không bị nghẽn cổ chai, nhóm áp dụng **3 Cổng Nghiệm thu bắt buộc** tiếp theo:

1. **Gate 2A — Unblock Modeling & Governance (TV4 $\rightarrow$ TV3):**
   - TV4 hoàn thiện `FR-EV-01` (`metrics.py`, sửa mặc định `votes_col="eval_num_votes"`) + `FR-EV-02` (`registry.py`) và gỡ `xfail` ở `test_metrics_and_gate.py`.
   - TV3 hoàn thiện `FR-ML-01` (4 biểu đồ EDA) + `FR-ML-02` (Baselines & `split_by_year`) và gỡ `xfail` liên quan.
2. **Gate 2B — Model Freeze, XAI & Conformal Sign-off (TV3 $\rightarrow$ TV4 $\rightarrow$ TV5):**
   - TV3 hoàn thiện `FR-ML-03..05` (`model_comparison.csv`, `ablation_study.csv`, Optuna trên `Val 2024`, bàn giao artifact `Train`-fitted + full artifact lên MLflow).
   - TV4 hoàn thiện `FR-EV-03..05` (Conformal 80% thỏa `NFR-ML-04`, SHAP thỏa `NFR-ML-05`, Model Gate gắn alias `production`, chấm khóa `Test 2025` đúng 1 lần + Top-20 Error Analysis).
   - **Điều kiện qua Gate 2B:** `0` test `xfail` còn sót trong toàn bộ repo; CI xanh 100%; `C901 = 0`.
3. **Gate 3 — End-to-End Production, Docker & Prospective Live Eval (TV5 + TV4 + TV1 + TV2):**
   - TV2 tối ưu RAM pre-index `people_history` đạt `< 60 ms` (`NFR-PF-01`); TV5 hoàn thiện `RealPredictionService`, UI 3 tab thật và `docker compose up --build` (`FR-SV-02..04`).
   - TV1 chạy `snapshot_job.py` định kỳ; TV4 chốt báo cáo **Prospective Live Evaluation** trên `10–20` phim mới `2026+` và báo cáo **KS-test Drift** (`FR-EV-06`).
   - Diễn tập thành công 3 kịch bản Demo trực tiếp trước hội đồng (phim cached `< 0.5s`, phim mới on-demand `< 15s`, phim thiếu budget hiển thị cảnh báo + khoảng tin cậy rộng hơn).

> [!IMPORTANT]
> **Hai điểm lệch kỹ thuật nhỏ cần xử lý ngay khi triển khai theo SRS này:**
> 1. Trong [metrics.py](../src/movierating/evaluation/metrics.py), tham số stub hiện ghi `votes_col: str = "num_votes"`, nhưng theo Gold Contract của TV2, cột metadata trong `feature_table.parquet` có tên **`eval_num_votes`** (vì `num_votes` thuộc `FORBIDDEN_LEAKAGE_COLUMNS`). TV4 cần đổi mặc định sang `"eval_num_votes"` khi cài đặt `FR-EV-01`.
> 2. Trên `main` (PR #7), kiểm tra skew thực tế trên 92 cột cho thấy *Gladiator II* đạt `6.94e-17` nhưng *The Killer's Game* đạt `4.63e-08` (sai số `float32` đặc trưng khi chạy batch vs single tensor qua `SentenceTransformer`). SRS đã quy định ngưỡng tách bạch trong `NFR-ML-06` (`< 1e-12` cho phép tính `float64` xác định và `< 1e-6` cho đường dẫn neural `float32`) để vừa chặt chẽ vừa phản ánh đúng bản chất số học máy tính.
