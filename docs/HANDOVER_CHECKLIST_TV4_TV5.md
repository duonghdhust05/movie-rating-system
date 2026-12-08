# Checklist Bàn giao & Hoàn thiện trước Code Freeze — TV4 & TV5

> **Ngày lập:** `2026-12-09`  
> **Kiến trúc hiện hành (v3.0):** **Frozen Jina v5 Nano × TabM (ICLR 2025)** trên bộ dữ liệu IMDb chuẩn **45 cột** (5 metadata + **38 tabular** + **2 raw text** `primary_title`, `movie_text`)  
> **Tài liệu nguồn chuẩn:** [SRS.md](./SRS.md) (`v3.0.0`) | [feature_description.md](./feature_description.md) | [TV3_eda_modeling.md](./playbooks/TV3_eda_modeling.md) | [TV4_eval_xai_mlops.md](./playbooks/TV4_eval_xai_mlops.md) | [TV5_api_ui_integration.md](./playbooks/TV5_api_ui_integration.md)  
> **Mục tiêu:** Hoàn tất toàn bộ các đầu việc còn thiếu của **TV4** và **TV5** để chốt **Code Freeze Checkpoint (`v1.0-code-freeze`)**, chuyển sang **Setup → Demo thử → Deploy/Test thật (`USE_MOCK=false`) → Thuyết trình & Báo cáo môn học**.

---

## 1. Snapshot hiện trạng bàn giao từ TV1, TV2, TV3 (Đã hoàn tất & Kiểm chứng)

| Phân hệ | Chủ trì | Trạng thái | Artifact / Mã nguồn đã sẵn sàng bàn giao |
| :--- | :---: | :---: | :--- |
| **Ingestion & DB** | **TV1** | **Done** | `data/processed/movierating.duckdb` (159 MB, `236,029` phim raw, `126,036` có rating), [ondemand.py](../src/movierating/ingestion/ondemand.py) (đã bổ sung `writer_nconsts`, `primary_title`, `people_meta`, tie-breaker `nconst`), [snapshot_job.py](../src/movierating/ingestion/snapshot_job.py). |
| **Data Prep & Features** | **TV2** | **Done (0 skew)** | [transformer.py](../src/movierating/preparation/transformer.py), [history_features.py](../src/movierating/preparation/history_features.py), [cohort.py](../src/movierating/preparation/cohort.py), [cleaners.py](../src/movierating/preparation/cleaners.py). Đã rebuild `data/processed/imdb_processed.{parquet,csv}` (**54,456 × 45**), `imdb_feature_schema.json`, `models/people_history_index.joblib` — đối chiếu **0 sai lệch (`atol=1e-12` + exact text)** với SQL Cell 6 của notebook TV3. |
| **EDA & Modeling** | **TV3** | **Done (Model đã xuất)** | Đã cơ cấu xong [modeling/](../src/movierating/modeling/) (`eda.py`, `preprocessing.py`, `embeddings.py`, `baselines.py`, `train.py`, `inference.py`), pass real TabM smoke test trên CPU. Kết quả Test 2025 thực nghiệm: **`E02_Jina_TabM` MAE = `0.78583`, RMSE = `1.06401`, R² = `0.42766`** (vượt `E01_TabM` MAE `0.80016`). |
| **Serving Adapter & UI** | **TV2/TV5** | **Sẵn sàng nối** | `IMDbRatingPredictorAdapter` trong [service.py](../src/movierating/serving/service.py) đã nối xong 40-col serving → `IMDbRatingPredictor`, tự đọc `conformal_calibration.json` và tính Top-5 occlusion factors; [ui/app.py](../ui/app.py) đã đổi toàn bộ sang tiếng Anh. |
| **3-Tier Test Suite** | **Chung** | **`111 passed, 1 xfailed`** | Chỉ còn duy nhất 1 `xfail` (`test_shap_explain_single_matches_prediction` của TV4). |

---

## 2. Checklist Bàn giao cho TV4 — Evaluation, XAI & MLOps (`Tran Sy Nguyen`)

> **Lưu ý kiến trúc quan trọng:** Model chính thức TV3 chốt là **PyTorch TabM + Frozen Jina v5 Nano** (`E02_Jina_TabM.pt`), **không phải** LightGBM/XGBoost. Các module còn lại của TV4 cần đọc trực tiếp artifact từ `models/IMDb_Model_Handover/` (và vẫn giữ tương thích unit test cho cây nếu cần gỡ `xfail`).

### Đã hoàn tất (đang có trong working tree nhánh `feat/tv4-eval-xai-mlops`)
- [x] `W4.1` — [metrics.py](../src/movierating/evaluation/metrics.py): `compute_regression_metrics()`, `should_promote_model()`, `relative_improvement()`, `evaluate_by_slices()` (`votes_col="eval_num_votes"`), pass `tests/unit/test_metrics_and_gate.py`.
- [x] `W4.2` *(bản sklearn)* — [registry.py](../src/movierating/evaluation/registry.py): `setup_mlflow()`, `log_model_run()`, `promote_to_production()`, `load_production_model()`, pass `tests/unit/test_tv4_registry.py`.

### Cần hoàn thành nốt trước Code Freeze

- [ ] **TV4-1 · Conformal Prediction 80% ([conformal.py](../src/movierating/evaluation/conformal.py)) → Xuất `conformal_calibration.json`**
  - **Cần làm:**
    - Cài Split Conformal trên phần dư `|y_val - y_hat_val|` của `E02_Jina_TabM` trên tập `Val 2024` (`alpha = 0.20`, mức bao phủ 80%): tính $q_{1-\alpha}$ theo công thức finite-sample quantile $\frac{\lceil (n+1)(1-\alpha)\rceil}{n}$.
    - Cài `predict_with_interval()` trả `(y_hat, ci_lower, ci_upper)` kẹp trong `[1.0, 10.0]`.
    - Xuất file **`models/IMDb_Model_Handover/conformal_calibration.json`** theo đúng schema mà `IMDbRatingPredictorAdapter` ([service.py#L221-L231](../src/movierating/serving/service.py#L221-L231)) tự động đọc:
      ```json
      {"q_hat": 1.32, "coverage": 0.80, "experiment": "E02_Jina_TabM", "calibration_split": "val_2024"}
      ```
  - **Nghiệm thu (DoD):** Unit test xác nhận `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; Empirical Coverage trên `Test 2025` đạt trong **`[75.0%, 85.0%]`**.

- [ ] **TV4-2 · Explainability Local & Global ([xai.py](../src/movierating/evaluation/xai.py)) → Gỡ `xfail` cuối & xuất `shap_summary.png`**
  - **Cần làm:**
    - Cài `build_explainer()` và `explain_single(explainer, X_single_row, top_k=5)` trả Top-5 dict `[{"feature", "value", "shap_impact"}]` giảm dần theo `|shap_impact|` để gỡ `@pytest.mark.xfail` ở `test_shap_explain_single_matches_prediction` ([test_behavioral_smoke.py#L213](../tests/ml_invariants/test_behavioral_smoke.py#L213)).
    - Chạy phân tích đóng góp đặc trưng toàn cục (permutation / occlusion importance trên 35 đặc trưng bảng + nhóm `movie_text` 256d của `E02_Jina_TabM` trên `Test 2025`) và xuất biểu đồ **`docs/reports/shap_summary.png`** để Tab 2 Streamlit (`ui/app.py`) tự động hiển thị.
  - **Nghiệm thu (DoD):** Toàn bộ `tests/` đạt **`0 xfailed`**; `docs/reports/shap_summary.png` tồn tại và rõ nét.

- [ ] **TV4-3 · Cập nhật [registry.py](../src/movierating/evaluation/registry.py) hỗ trợ log gói PyTorch/Handover của TV3 lên MLflow**
  - **Cần làm:**
    - Bổ sung hàm `log_handover_run(handover_dir, params, metrics, ...)` (giữ nguyên `log_model_run()` cũ để không vỡ `test_tv4_registry.py`): kiểm tra leakage trên `selected_features.json` bằng `find_leakage_columns()`, log `mlflow.log_artifacts(handover_dir, artifact_path="handover")`, log metrics `Val 2024` & `Test 2025`, và chạy Model Gate `promote_to_production()` so với `ConstantMedianBaseline` (`>= 5%` cải thiện MAE).
  - **Nghiệm thu (DoD):** Unit test xác nhận từ chối promote khi `< 5%` hoặc có cột leakage, chấp nhận khi đạt gate; MLflow UI hiển thị run `E01_TabM` & `E02_Jina_TabM`.

- [ ] **TV4-4 · Đánh giá độc lập `Test 2025` + Top-20 Error Analysis ([error_analysis.py](../src/movierating/evaluation/error_analysis.py))**
  - **Cần làm:**
    - Chạy `evaluate_by_slices()` trên dự đoán `Test 2025` của `E02_Jina_TabM` (`overall`, `votes_band` `100-999` vs `>=1000`, `is_debut_director`, `is_debut_cast`, `genre_*`).
    - Cài `export_top_errors(df_test, output_path, top_n=20)` lọc Top-20 phim có `|target_rating - y_hat|` lớn nhất.
    - Xuất đầy đủ báo cáo vào `docs/reports/`:
      - `docs/reports/model_comparison.csv` *(ConstantMedianBaseline vs GenreMeanBaseline vs E01_TabM vs E02_Jina_TabM — hiển thị trên Tab 2 UI)*
      - `docs/reports/test_2025_evaluation.json` & `docs/reports/test_2025_slices.csv`
      - `docs/reports/top20_errors_test2025.csv`
  - **Nghiệm thu (DoD):** Unit test cho `export_top_errors()` xanh; 4 tệp báo cáo có mặt đầy đủ trong `docs/reports/`.

- [ ] **TV4-5 · Data Drift KS-Test ([drift.py](../src/movierating/evaluation/drift.py))**
  - **Cần làm:**
    - Cài `compute_feature_drift(reference_df, current_df, numeric_cols)` dùng `scipy.stats.ks_2samp` phát hiện dịch chuyển phân phối giữa `Train (2015–2023)` vs `Test (2025)` và `Prospective (2026+)` trên **10 biến liên tục thực có**: `runtime_minutes`, `director_prev_movies_count`, `director_prev_avg_rating`, `cast_top3_prev_movies_sum`, `cast_top3_prev_avg_rating`, `director_age`, `writer_age`, `cast_top3_avg_age`, `cast_top3_min_age`, `cast_top3_max_age`.
    - Xuất **`docs/reports/drift_report.json`** + unit test.
  - **Nghiệm thu (DoD):** Unit test xác nhận phát hiện drift trên dữ liệu dịch chuyển nhân tạo và không báo giả trên cùng phân phối.

- [ ] **TV4-6 · Prospective Live Evaluation ([prospective.py](../src/movierating/evaluation/prospective.py))**
  - **Cần làm:**
    - Cài `evaluate_prospective_predictions(db_conn, min_num_votes=100)` join bảng `predictions` với `rating_snapshots` mới nhất (chỉ tính phim `>= 100` votes), trả DataFrame gồm `tconst`, `query_title`, `y_hat`, `ci_lower`, `ci_upper`, `actual_rating`, `abs_error`, `in_interval`.
    - Sau khi TV5 khởi chạy API thật, gọi dự đoán cho `10–20` phim mới năm 2026, chạy `snapshot_job.py` (TV1) và xuất **`docs/reports/prospective_eval_2026.csv`**.
  - **Nghiệm thu (DoD):** Unit test khớp tính tay (cả phim chưa đủ 100 votes bị lọc ra đúng).

---

## 3. Checklist Bàn giao cho TV5 — Backend API, Web UI, Docker & CI (`Vu Nhat Minh Duong`)

> **Cảnh báo các điểm kỹ thuật bắt buộc xử lý trước khi build Docker / chạy CI / bật `USE_MOCK=false`:**

- [x] **TV5-1 · Đồng bộ dependency trong [pyproject.toml](../pyproject.toml) & `uv.lock` *(Đã hoàn tất trước khi mở PR v3.0)***
  - **Đã thực hiện:** Bổ sung `tabm==0.0.3`, `peft>=0.15.2`, `matplotlib>=3.9` vào `[project].dependencies`, thêm `"notebooks"` vào `[tool.ruff].extend-exclude`, chạy `uv lock` và kiểm chứng `uv sync --frozen` xanh.

- [ ] **TV5-2 · Thống nhất `DATABASE_URL` mặc định & Đặt gói `IMDb_Model_Handover/` vào `models/`**
  - **Vấn đề hiện tại:** File DuckDB thật nằm ở `data/processed/movierating.duckdb` (khớp [docker-compose.yml#L27](../docker-compose.yml#L27)), nhưng [config.py#L32](../src/movierating/config.py#L32) và [.env.example#L2](../.env.example#L2) vẫn để `duckdb:///data/movierating.duckdb`.
  - **Cần làm:**
    - Đồng bộ mặc định `DATABASE_URL=duckdb:///data/processed/movierating.duckdb` ở `config.py` và `.env.example` (kiểm tra lại `tests/contracts/test_config_and_schemas.py` nếu cần cập nhật assertion tương ứng).
    - Giải nén `IMDb_Model_Handover.zip` từ TV3 vào **`models/IMDb_Model_Handover/`** (gồm `E02_Jina_TabM.pt`, `E01_TabM.pt`, `tabular_preprocessing.npz`, `text_preprocessing.npz`, `embedding_config.json`, `selected_features.json`, `validation_results.csv`, `inference.py`) và đặt thêm `conformal_calibration.json` từ TV4.
    - Xác nhận khi `USE_MOCK=false`, `create_service()` trong [api.py#L23-L34](../src/movierating/serving/api.py#L23-L34) tự động gắn `IMDbRatingPredictorAdapter(model_dir=..., experiment="E02_Jina_TabM")`.

- [ ] **TV5-3 · Đồng bộ tiếng Anh 100% ở cảnh báo API & Xuất đầy đủ ảnh EDA/Báo cáo cho Tab 2 UI**
  - **Cần làm:**
    - Dịch 3 chuỗi cảnh báo trong `_build_feature_warnings()` ([service.py#L73-L81](../src/movierating/serving/service.py#L73-L81)) và 1 chuỗi mock warning ([service.py#L149](../src/movierating/serving/service.py#L149)) sang tiếng Anh để đồng nhất 100% với [ui/app.py](../ui/app.py) *(cập nhật assertion tương ứng trong `test_real_service_emits_debut_and_missing_runtime_warnings`)*.
    - Chạy `generate_eda_reports()` ([eda.py](../src/movierating/modeling/eda.py)) trên `data/processed/imdb_processed.parquet` xuất các tệp `docs/reports/eda_*.png` để Tab 2 *Analytics* của Streamlit hiển thị đủ: TV2 Cohort Audit + TV3 EDA + `model_comparison.csv` + TV4 `shap_summary.png`.

- [ ] **TV5-4 · Tinh chỉnh [Dockerfile](../Dockerfile) & [docker-compose.yml](../docker-compose.yml) cho PyTorch + Jina v5 Nano**
  - **Cần làm:**
    - Mount volume cache HuggingFace (`./.cache/huggingface:/root/.cache/huggingface`) vào service `api` trong `docker-compose.yml` để tránh tải lại weights Jina v5 Nano sau mỗi lần restart container.
    - Tăng `healthcheck.start_period` của service `api` từ `15s` lên **`120s`** (lần startup đầu nạp `people_history_index.joblib` + TabM + Jina encoder cần thời gian khởi tạo lâu hơn 15s).
    - Kiểm tra mức tiêu thụ RAM bằng `docker stats` khi chạy cả 3 container (`mlflow`, `api`, `ui`) với `USE_MOCK=false`.

- [ ] **TV5-5 · Làm sạch format toàn repo & mở rộng GitHub Actions CI ([ci.yml](../.github/workflows/ci.yml))**
  - **Cần làm:**
    - Chạy `uv run ruff format src/movierating/ingestion/imdb_tsv.py src/movierating/ingestion/snapshot_job.py` để toàn bộ `src/`, `ui/`, `tests/` đạt `0` lỗi format.
    - Cập nhật dòng `ruff format --check` trong [ci.yml#L27](../.github/workflows/ci.yml#L27) phủ toàn bộ `src/ ui/ tests/` (bao gồm `modeling/` và `evaluation/`).
    - Xác nhận CI 3 tầng xanh 100% với **`0 failed, 0 xfailed, 0 skipped`**.

- [ ] **TV5-6 · Chạy Demo & Test E2E Production (`USE_MOCK=false`) trước thuyết trình**
  - **Cần làm:** Khởi chạy `docker compose up --build` (với `USE_MOCK=false`) và kiểm chứng trực tiếp trên `http://localhost:8501` theo **4 kịch bản bắt buộc**:
    1. **Veteran movie (`tt15398776` — *Oppenheimer*):** kiểm tra điểm dự đoán trong `[1, 10]`, khoảng tin cậy 80% Conformal, Top-5 factors có cả đặc trưng bảng & `movie_text`, bản ghi được lưu vào bảng `predictions`.
    2. **Debut / 2026 movie:** nhập phim mới 2026 hoặc đạo diễn chưa có lịch sử → kiểm tra hiện cảnh báo minh bạch trên UI, không trả `500`.
    3. **Error 404 (`tt99999999`):** kiểm tra hiển thị thông báo `Movie not found` rõ ràng.
    4. **Tab 2 Analytics & Tab 3 Live Tracking:** xác nhận toàn bộ ảnh PNG, bảng CSV, KPI `Total Predictions / With Actual Rating / Empirical Coverage (80%) / Live MAE` và tô màu `Within interval` / `Outside interval` hoạt động chuẩn.
  - Ghi lại latency thực tế (`fetch_ms`, `transform_ms`, `infer_shap_ms`, `total_ms`) từ log container `api` và chụp ảnh màn hình UI + MLflow UI cho báo cáo & slide.

---

## 4. Cổng Chốt Checkpoint → Setup → Demo → Deploy → Báo cáo (Go / No-Go)

| Giai đoạn | Chủ trì | Điều kiện Go / No-Go để qua bước tiếp theo |
| :--- | :---: | :--- |
| **Gate A · Hoàn tất TV4** | TV4 | Hoàn thành `TV4-1` → `TV4-6`; có `conformal_calibration.json`, `shap_summary.png`, `model_comparison.csv`, `test_2025_*`, `drift_report.json`, `prospective_eval_2026.csv`; **`0 xfailed`** trên toàn repo. |
| **Gate B · Code Freeze (`v1.0-code-freeze`)** | TV5 + Cả nhóm | Hoàn thành `TV5-1` → `TV5-5`; toàn bộ nhánh đã merge vào `main`; `uv run ruff check src tests ui` = 0, `uv run ruff format --check src tests ui` = 0, `uv run pytest tests/ -v` xanh 100%; gắn git tag `v1.0-code-freeze`. |
| **Gate C · Setup & Deploy/Test thật** | TV5 (+ TV1/TV4) | `docker compose up --build` với `USE_MOCK=false` chạy sạch trên **≥ 2 máy** (máy thuyết trình + máy dự phòng); `/health` trả `{"status":"ok","mode":"production"}`; cả 4 kịch bản demo chạy thông, đo xong RAM & p95 latency. |
| **Gate D · Báo cáo & Thuyết trình** | Cả 5 TV | Số liệu trong báo cáo & slide lấy 100% từ artifact đã kiểm chứng (`cohort_threshold_report.md`, `eda_*.png`, `model_comparison.csv`, `test_2025_*`, `drift_report.json`, `prospective_eval_2026.csv`, ảnh chụp Streamlit & MLflow). |
