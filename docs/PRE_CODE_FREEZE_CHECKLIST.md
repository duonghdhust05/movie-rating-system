# Checklist Tổng Thể Trước Code Freeze (`v1.0-code-freeze`) & Live Demo

> **Ngày lập:** `2026-12-09`  
> **Kiến trúc hiện hành (v3.0):** **Frozen Jina v5 Nano × TabM (ICLR 2025)** trên bộ dữ liệu IMDb chuẩn **45 cột** (5 metadata + **38 tabular** + **2 raw text** `primary_title`, `movie_text`)  
> **Tài liệu gốc:** [SRS.md](./SRS.md) (`v3.0.0`) | [HANDOVER_CHECKLIST_TV4_TV5.md](./HANDOVER_CHECKLIST_TV4_TV5.md) | [feature_description.md](./feature_description.md)  
> **Mục tiêu:** Chốt toàn bộ đầu việc còn lại của **TV3, TV4, TV5** (và phối hợp vận hành **TV1**) trước khi gắn tag **`v1.0-code-freeze`**, triển khai chéo trên máy thuyết trình dự phòng và chạy **Live Demo thực tế (`USE_MOCK=false`)**.

---

## 1. Hiện trạng Tổng thể Repo, PR & Phân hệ (`2026-12-09`)

| Phân hệ / Nhánh | Trạng thái | Tóm tắt kết quả đã đạt | Ghi chú điều phối |
| :--- | :---: | :--- | :--- |
| **TV1 (`storage/`, `ingestion/`)** | **95% Verified** | `db.py`, `imdb_tsv.py` (`236,029` phim raw, `126,036` có rating), `ondemand.py`, `snapshot_job.py` (unit test xanh). | **PR #12** (`feat/tv1-imdb-web-crawler`) **giữ nguyên trạng thái `OPEN`** chờ yêu cầu mới; còn chạy live `snapshot_job.py` cho phim `2026+`. |
| **TV2 (`preparation/`)** | **100% Verified** | `imdb_processed.{parquet,csv}` (`54,456 × 45`, **0 skew** `atol=1e-12` vs Cell 6 TV3), `people_history_index.joblib`, `cohort_threshold_report.md`. | Đã hoàn tất 100%; hỗ trợ đối chiếu số liệu cho báo cáo/slide. |
| **TV3 (`modeling/`)** | **95% Verified** | `eda.py`, `preprocessing.py`, `embeddings.py`, `baselines.py`, `train.py`, `inference.py`, gói `models/IMDb_Model_Handover/` (`E02_Jina_TabM` Test 2025 MAE `0.78583`, RMSE `1.06401`, R² `0.42766`), 6 ảnh `eda_*.png` + 9 CSV EDA đã xuất. | Cần xác nhận lại báo cáo EDA & đóng gói chuẩn bộ artifact ngoài Git phục vụ máy thuyết trình thứ 2. |
| **TV4 (`evaluation/`) — PR #14** | **90% (PR #14 OPEN)** | PR #14 (`78528ba`, CI **PASS**) đã xong code & báo cáo TV4-1→TV4-6: `conformal.py` (`q_hat=1.199152`, Test cov `78.43%`), `xai.py` + `shap_summary.png` + **gỡ `xfail` cuối**, `registry.py`, `model_comparison.csv`, `test_2025_*`, `top20_errors_test2025.csv`, `drift_report.json`, `prospective.py`. | Cần merge **PR #14** vào `main`, log run thật lên MLflow server và chạy live `tv4_prospective_eval.py` khi có snapshot mới. |
| **TV5 (`serving/`, `ui/`, Ops)** | **95% (Merge PR)** | Hoàn tất `TV5-1`→`TV5-5`, đồng bộ Tab 3 Live Tracking + nhãn Occlusion + báo cáo Test 2025 theo TV4, và đã chạy thành công `TV5-6` Docker `USE_MOCK=false` (3 container healthy, ~`3.47 GiB` RAM, 4 kịch bản demo pass). | Sau khi merge PR #14 vào `main`: verify `0 xfailed`, gắn tag `v1.0-code-freeze`, chạy lại Docker kiểm chứng Tab 2/3 & test chéo máy thứ 2. |

---

## 2. Checklist Chi tiết cho TV3 (`Lang Hong Nguyet Anh`)

- [ ] **TV3-F1 · Đối chiếu 6 biểu đồ & 9 bảng CSV EDA mới xuất (`docs/reports/eda_*`):**
  - Kiểm tra lại các tệp `eda_target_distribution.png`, `eda_genre_rating.png`, `eda_missing_values.png`, `eda_correlation_heatmap.png`, `eda_mutual_information.png`, `eda_text_length.png` và các CSV (`feature_quality.csv`, `genre_statistics.csv`, `high_correlation_pairs.csv`, `missing_value_impact.csv`, `mutual_information.csv`, `target_correlation.csv`, `text_coverage.csv`, `text_statistics.csv`, `year_statistics.csv`) vừa xuất từ `generate_eda_reports()` khớp số liệu với [notebooks/IMDb_Rating_Jina_TabM.ipynb](../notebooks/IMDb_Rating_Jina_TabM.ipynb).
- [ ] **TV3-F2 · Chuẩn hóa gói bàn giao `IMDb_Model_Handover/` cho máy thuyết trình dự phòng:**
  - Xác nhận trọn bộ file trong `models/IMDb_Model_Handover/` (`E01_TabM.pt`, `E02_Jina_TabM.pt`, `tabular_preprocessing.npz`, `text_preprocessing.npz`, `embedding_config.json`, `selected_features.json`, `validation_results.csv`, `inference.py`) và đảm bảo có bản sao `evaluation_data.npz` đặt thống nhất với đường dẫn mặc định của script TV4 (`models/IMDb_Model_Handover/evaluation_data.npz` hoặc giữ khớp với `data/processed/evaluation_data.npz`).
- [ ] **TV3-F3 · Chốt số liệu Modeling cho Báo cáo & Slide:**
  - Chốt đúng số liệu từ `docs/reports/model_comparison.csv` & `docs/reports/test_2025_evaluation.json` (`ConstantMedianBaseline` vs `GenreMeanBaseline` vs `E01_TabM` vs `E02_Jina_TabM`, kiến trúc `< 1M` trainable params, TabM + Frozen Jina v5 Nano 256d), không trích nhầm số liệu lưu trữ trong `expired/`.

---

## 3. Checklist Chi tiết cho TV4 (`Tran Sy Nguyen`)

- [ ] **TV4-F1 · Rà soát & Merge PR #14 (`feat/tv4-conformal-xai-monitoring`) vào `main`:**
  - Hoàn tất review và merge **PR #14** (`78528ba`) vào `main` để đưa toàn bộ module `conformal.py`, `xai.py`, `error_analysis.py`, `drift.py`, `prospective.py`, các báo cáo `docs/reports/*` và gỡ bỏ `@pytest.mark.xfail` cuối cùng (`test_shap_explain_single_matches_prediction`) lên `main`.
- [ ] **TV4-F2 · Rà soát 2 điểm kỹ thuật nhỏ trước/ngay sau khi merge PR #14:**
  - Kiểm tra fallback đường dẫn `--npz` / `evaluation_data.npz` trong `scripts/tv4_conformal_calibration.py` và `scripts/tv4_build_reports.py` (hiện mặc định đọc `models/IMDb_Model_Handover/evaluation_data.npz`, trong khi workspace hiện đặt file này ở `data/processed/evaluation_data.npz`).
  - Rà soát hàm `load_production_model()` ở cuối `src/movierating/evaluation/registry.py` (hiện vẫn gọi `mlflow.sklearn.load_model`, chưa nạp trực tiếp gói PyTorch từ `log_handover_run()`), hoặc ghi rõ trong docstring là hàm legacy cho sklearn baseline trong khi serving dùng `IMDbRatingPredictorAdapter`.
- [ ] **TV4-F3 · Log runs thật (`E01_TabM` & `E02_Jina_TabM`) lên MLflow Server cho buổi Demo:**
  - Khi container `mlflow` (`http://localhost:5000`) đang chạy hoặc dùng backend chung `mlruns/mlflow.db`, chạy:
    ```bash
    MLFLOW_TRACKING_URI=http://localhost:5000 uv run python scripts/tv4_build_reports.py --mlflow
    ```
  - Xác nhận trên MLflow UI (`http://localhost:5000`) hiển thị đủ 2 run `E01_TabM` và `E02_Jina_TabM`, đủ metrics `Val 2024` / `Test 2025`, artifact `handover/` và alias `production` cho `E02_Jina_TabM`.
- [ ] **TV4-F4 · Chạy Live Prospective Evaluation (`TV4-6`) cùng TV1 & TV5:**
  - Sau khi TV5 gọi dự đoán `10–20` phim năm `2026` và TV1 chạy `snapshot_job.py`, chạy:
    ```bash
    uv run python scripts/tv4_prospective_eval.py
    ```
  - Kiểm chứng `docs/reports/prospective_eval_2026.csv` và `docs/reports/prospective_summary_2026.json` khớp 100% với KPI trên Tab 3 UI (`Eligible Actuals >= 100 votes`, `Empirical Coverage`, `Live MAE`).

---

## 4. Checklist Chi tiết cho TV5 (`Vu Nhat Minh Duong`)

- [ ] **TV5-F1 · Nghiệm thu toàn bộ `main` sau khi gộp PR TV5 & PR #14 (TV4) → Gắn tag `v1.0-code-freeze`:**
  - Sau khi cả PR của TV5 và **PR #14** đã vào `main`, kéo `main` mới nhất về và chạy trọn bộ Pipeline Gate 3 tầng:
    ```bash
    uv run ruff check src tests ui
    uv run ruff format --check src tests ui
    uv run pytest tests/unit/ tests/contracts/ tests/ml_invariants/ -v
    ```
  - Điều kiện bắt buộc: `0` lỗi lint/format, **`0 failed, 0 xfailed, 0 skipped`**.
  - Cập nhật trạng thái hoàn tất (`Verified` / `Done`) trong [HANDOVER_CHECKLIST_TV4_TV5.md](./HANDOVER_CHECKLIST_TV4_TV5.md) & [SRS.md §4 & §6](./SRS.md#L201-L297), rồi gắn tag:
    ```bash
    git tag -a v1.0-code-freeze -m "Code Freeze v1.0: TV1-TV5 integrated, 0 xfailed, Docker production verified"
    git push origin v1.0-code-freeze
    ```
- [ ] **TV5-F2 · Tạo tập dự đoán mẫu `10–20` phim năm 2026 phục vụ Prospective Live Tracking:**
  - Bật cụm Docker Production (`$env:USE_MOCK="false"; docker compose up -d --build`) và gọi dự đoán cho `10–20` phim `2026` (gồm cả phim `2026` đã đạt `>= 100` votes trên IMDb để chấm được sai số thực tế và phim debut/chưa có vote để minh họa cảnh báo).
  - Thực hiện đúng quy trình tránh khóa file DuckDB khi TV1/TV4 cập nhật snapshot:
    ```powershell
    docker compose stop api
    uv run python -m movierating.ingestion.snapshot_job
    uv run python scripts/tv4_prospective_eval.py
    docker compose start api
    ```
- [ ] **TV5-F3 · Kiểm chứng lại Docker UI sau khi merge PR #14 (Tab 2 & Tab 3 đầy đủ):**
  - Xác nhận trên `http://localhost:8501`:
    - **Tab 1 (*Predict New Movie*):** Demo 1 (*Oppenheimer*), Demo 2 (`Dune: Part Three` / phim debut `2026`), Demo 3 (`tt99999999` → `404`), hiển thị `Key Factors (Local Occlusion / SHAP)`.
    - **Tab 2 (*Analytics 2015–2025*):** Hiển thị đủ `cohort_threshold_audit.png`, 6 biểu đồ `eda_*.png`, `shap_summary.png` (Occlusion — TV4), cùng 5 bảng CSV (`model_comparison.csv`, `test_2025_slices.csv`, `top20_errors_test2025.csv`, `cohort_threshold_audit.csv`, `cohort_threshold_tradeoff.csv`).
    - **Tab 3 (*Live Tracking*):** Hiển thị đủ 4 KPI khớp quy tắc TV4 (`Pending (< 100 votes)`, `Historical snapshot (pre-prediction)`, `Within interval`, `Outside interval`).
- [ ] **TV5-F4 · Diễn tập triển khai trên máy thuyết trình thứ 2 (`Gate C` / `NFR-PO-01`) & Chụp bằng chứng (`Gate D`):**
  - Đóng gói và chép đủ 4 nhóm artifact ngoài Git sang máy thứ 2:
    1. `data/processed/movierating.duckdb`
    2. `models/people_history_index.joblib`
    3. `models/IMDb_Model_Handover/` *(đầy đủ weights + `conformal_calibration.json`)*
    4. `.cache/huggingface/` *(để khởi động offline/nhanh trong ~4s)*
  - Chạy `$env:USE_MOCK="false"; docker compose up -d --build` trên máy thứ 2, kiểm tra `/health` → `{"status":"ok","mode":"production"}`, đo RAM (`docker stats --no-stream`) & latency từ log container `api`, và chụp ảnh màn hình UI + MLflow UI cho slide/báo cáo.

---

## 5. Ghi chú Phối hợp TV1 & TV2 (Không chặn merge PR TV5)

- **TV1 (`Tran Tien Dung`):**
  - **PR #12 (`feat/tv1-imdb-web-crawler`):** Theo chỉ đạo hiện tại, **vẫn giữ trạng thái `OPEN`** chờ yêu cầu mới; không gộp vào luồng Code Freeze v3.0 trừ khi có quyết định thay đổi phạm vi.
  - Phối hợp chạy `uv run python -m movierating.ingestion.snapshot_job` sau khi TV5 tạo xong `10–20` dự đoán phim `2026` (dừng container `api` trước khi chạy); khuyến nghị thống nhất `snapshot_date` theo ngày `UTC` để khớp `predicted_at` của TV5 trên mọi múi giờ.
- **TV2 (`Ha Duc Duong`):**
  - Đã hoàn tất 100% (`5/5 FRs`, `0 skew` trên `54,456 × 40` cột); hỗ trợ rà soát số liệu [cohort_threshold_report.md](./reports/cohort_threshold_report.md) và [feature_description.md](./feature_description.md) khi hoàn thiện báo cáo môn học.

---

## 6. Cổng Chốt Chuyển Giai đoạn (Go / No-Go)

| Cổng | Điều kiện Go / No-Go |
| :--- | :--- |
| **Gate A · Hoàn tất TV3/TV4** | PR #14 merge vào `main`; MLflow UI có run `E01_TabM` & `E02_Jina_TabM`; toàn repo **`0 xfailed`**. |
| **Gate B · Code Freeze (`v1.0-code-freeze`)** | PR TV5 + PR #14 đã trên `main`; `ruff check` & `ruff format --check` = `0`; `pytest tests/ -v` xanh 100%; gắn tag `v1.0-code-freeze`. |
| **Gate C · Setup & Live Demo (`USE_MOCK=false`)** | `docker compose up -d --build` chạy sạch trên **≥ 2 máy**; 4 kịch bản demo trên `:8501` thông; có `prospective_eval_2026.csv` thật từ `snapshot_job.py` → `tv4_prospective_eval.py`. |
| **Gate D · Báo cáo & Thuyết trình** | 100% biểu đồ, số liệu và ảnh chụp lấy từ artifact đã kiểm chứng trên nhánh `main` tại `v1.0-code-freeze`. |
