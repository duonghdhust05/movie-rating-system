# Playbook TV4 — Evaluation, XAI, MLOps & Prospective Tracking

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả yêu cầu:** [SRS.md §4.4 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md) | **Audit ngưỡng `>= 100` (TV2):** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)
> **Nhánh Git gợi ý:** `feat/tv4-eval-xai-mlops`
> **Thư mục sở hữu:** [src/movierating/evaluation/](../../src/movierating/evaluation/)

---

## 1. High-Level — Vai trò & Tầm quan trọng của bạn

Bạn là **Giám khảo độc lập & Kỹ sư độ tin cậy AI (Evaluation, Explainability & MLOps)**. Một hệ thống hiện đại (2026–2027) không thể chỉ ném ra một con số vô hồn như `6.8`. Nhiệm vụ của bạn là đảm bảo mô hình của TV3 **giải thích được vì sao (`SHAP`)**, **biết mình tự tin đến đâu (`Conformal Prediction`)**, **được quản lý phiên bản (`MLflow`)**, và **được kiểm chứng trên phim mới ra rạp ngoài đời thật (`Prospective Evaluation`)**.

- **Bạn nhận từ ai:**
  - Nhận experiments & model artifact từ **TV3** — đã chốt phạm vi **1 cấu hình dữ liệu duy nhất** (`data/processed/imdb_processed.parquet` / `.csv`, 33 features IMDb sạch, **không** chạy Ablation nhiều config).
  - Nhận bảng `rating_snapshots` cập nhật hằng tuần từ **TV1** để đối chiếu điểm thật.
- **Bạn giao cho ai:**
  - Giao **Model `Production` trên MLflow Registry** + hàm **`explain_single()`** + **`predict_with_interval()`** cho **TV5** tích hợp vào FastAPI & UI.
  - Giao **Báo cáo đánh giá Test 2025 + Error Analysis + Bảng theo dõi phim mới cuối 2026** cho cả nhóm bảo vệ.
- **Nếu bạn làm sai, dự án gãy ở đâu?**
  - Nếu thiếu MLflow / Model Gate: TV3 và TV5 sẽ truyền tay file `.joblib` thủ công, rất dễ nhầm phiên bản model cũ/mới.
  - Nếu thiếu Conformal (`predict_with_interval`) hoặc SHAP (`explain_single`): API `POST /predict` của TV5 **không thể chạy đúng Prediction API Contract** (`confidence_interval` và `top_factors` là trường bắt buộc).
  - Nếu thiếu Prospective Evaluation (chỉ đánh giá trên dữ liệu tĩnh 2025): hệ thống chưa chứng minh được năng lực chạy trên phim mới thực tế ngoài đời.
- **Lưu ý phân định vai trò (Không phải Software QA) & Phối hợp với TV3:**
  - Bản chất TV4 là **ML Evaluation, XAI & MLOps Engineer** (trực tiếp viết mã production chạy trên đường dẫn `/predict` + hạ tầng MLflow + đánh giá khoa học), **không phải** QA tester viết test hộ các thành viên khác (mỗi thành viên tự viết 3-Tier TDD tests cho module của mình).
  - File [metrics.py](../../src/movierating/evaluation/metrics.py) thuộc TV4 làm **Single Source of Truth** (công thức chuẩn + Model Gate + Slice Audit) để TV3 **import dùng chung** trong `train.py`/`tune.py`. **Ưu tiên số 1 của TV4** là mở sớm PR Wave 1 cho `metrics.py` (lưu ý đổi default `votes_col="eval_num_votes"` khớp Gold Contract) và `registry.py` để mở khóa cho TV3.

---

## 2. Kiến thức chuyên môn cốt lõi (Zero-to-One)

1. **MLflow Tracking & Model Registry:** Hãy hình dung MLflow như **GitHub dành cho mô hình AI**. Mỗi lần TV3 chạy thử nghiệm, MLflow ghi lại tham số (`learning_rate`), điểm (`val_mae`), và lưu file model. TV4 kiểm tra thấy model đạt chuẩn thì bấm chuyển trạng thái nó thành **`Production`**. TV5 chỉ việc gọi `"lấy cho tôi model đang gắn mác Production"` mà không cần quan tâm tên file.
2. **SHAP (SHapley Additive exPlanations):** Giải thích theo kiểu cộng trừ công bằng. Xuất phát từ điểm trung bình của toàn bộ phim (`base_value`, ví dụ `5.78`), SHAP tính chính xác từng đặc trưng trong bộ 33 cột đóng góp bao nhiêu:
   - `director_prev_avg_rating = 8.1` $\rightarrow$ `+0.48`
   - `cast_top3_prev_avg_rating = 7.4` $\rightarrow$ `+0.25`
   - `runtime_minutes = 135` $\rightarrow$ `+0.18`
   - `genre_Horror = 1` $\rightarrow$ `-0.18`
   - Tổng lại đúng bằng dự đoán cuối `6.51`.
3. **Conformal Prediction (`MAPIE`):** Dự đoán một con số `6.7` luôn có sai số. Conformal Prediction dùng phần sai số thực tế trên tập hiệu chỉnh (*calibration set*, ví dụ tập `Val 2024`) để tạo ra khoảng tin cậy `[lower, upper]` (ví dụ `[6.0, 7.4]`) với **cam kết toán học**: ít nhất `80%` phim mới ngoài đời thật sẽ có điểm rơi vào trong khoảng này.
4. **Prospective Evaluation (Đánh giá xuôi theo thời gian thực):** Khác với test trên tập 2025 đã biết đáp án, ta chọn **10–20 phim chuẩn bị/vừa ra rạp cuối năm 2026** khi chúng chưa có đủ vote IMDb, lưu dự đoán vào bảng `predictions` kèm ngày giờ, rồi đợi 1–3 tuần sau lấy rating IMDb thật từ `rating_snapshots` để đối chiếu.

---

## 3. Bắt đầu ngay TRƯỚC buổi họp Wave 0 (Pre-Wave-0 Self-Start)

Các file khung trong `src/movierating/evaluation/` đã tạo sẵn. Bạn có thể làm **4 việc này ngay hôm nay** mà không cần chờ TV1/TV2/TV3 xong dữ liệu:

1. **Chạy thử MLflow Tracking local (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`)** và hoàn thiện [src/movierating/evaluation/registry.py](../../src/movierating/evaluation/registry.py) để TV3 dùng ngay từ Wave 1.
2. **Hoàn thiện [src/movierating/evaluation/metrics.py](../../src/movierating/evaluation/metrics.py):** Cài đặt `compute_regression_metrics(y_true, y_pred)` (`mae`, `rmse`, `r2`, `within_0_5_pct`, `within_1_0_pct`) và `should_promote_model()`.
3. **Hoàn thiện [src/movierating/evaluation/xai.py](../../src/movierating/evaluation/xai.py) và [conformal.py](../../src/movierating/evaluation/conformal.py):** Chạy thử `TreeExplainer` và `MapieRegressor` trên một `LGBMRegressor` giả lập 60 dòng.
4. **Mở [tests/unit/test_metrics_and_gate.py](../../tests/unit/test_metrics_and_gate.py)** và [tests/ml_invariants/test_behavioral_smoke.py](../../tests/ml_invariants/test_behavioral_smoke.py), gỡ `@pytest.mark.xfail(...)` sau khi cài đặt và chạy `uv run pytest tests/unit/test_metrics_and_gate.py -v`.

---

## 4. Low-Level Step-by-Step Guide (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Wave 3)

### Wave 1 — MLflow & Khung đánh giá chuẩn

- **Bước 1.1: Thiết lập MLflow helper ([src/movierating/evaluation/registry.py](../../src/movierating/evaluation/registry.py))**
  - `setup_mlflow(experiment_name)`: trỏ về `settings.MLFLOW_TRACKING_URI` (`sqlite:///mlflow.db` hoặc server URL).
  - `log_model_run(model, params, metrics, model_name)`: hỗ trợ TV3 log gọn trong 1 dòng lệnh.
  - `promote_to_production(run_id, val_mae, baseline_mae)` (**Model Gate**): chỉ gắn alias `production` nếu `should_promote_model()` trả `True` (vượt baseline ít nhất 5%).

- **Bước 1.2: Viết Module Đánh Giá Chi Tiết ([src/movierating/evaluation/metrics.py](../../src/movierating/evaluation/metrics.py))**
  - Trả về: `mae`, `rmse`, `r2`, `within_0_5_pct`, `within_1_0_pct`.
  - `evaluate_by_slices(df)`: tính `MAE` riêng trên đúng các cột có trong `imdb_processed`:
    - Theo các thể loại lớn (`genre_Drama`, `genre_Documentary`, `genre_Horror`, `genre_Comedy`, `genre_Action`, `genre_Thriller`).
    - Theo trạng thái lịch sử nhân sự: **`is_debut_director == 1` vs `0`** và **`is_debut_cast == 1` vs `0`**.
    - Theo phân tầng số lượt vote: **`eval_num_votes` (`100–999` vs `>= 1000`)** để đối chứng độ nhiễu nhãn cùng báo cáo TV2 ([cohort_threshold_report.md](../reports/cohort_threshold_report.md)).
    - Theo năm phát hành (`release_year`).

### Wave 2 — SHAP Explainability, Conformal Prediction & Error Analysis

- **Bước 2.1: Tích hợp Conformal Prediction ([src/movierating/evaluation/conformal.py](../../src/movierating/evaluation/conformal.py))**
  - Dùng `mapie` (`MapieRegressor(estimator=best_model, method="plus", cv="prefit")`).
  - Fit phần hiệu chỉnh (*calibration*) trên tập **`Val 2024`** với `alpha = 0.20` (độ tin cậy **80%**).
  - Đóng gói `predict_with_interval(conformal_model, X_single) -> (y_hat, ci_lower, ci_upper)`.
  - Kiểm tra trên tập `Test 2025`: xem **Empirical Coverage** thực tế có đạt $\approx 80\%$ không và độ rộng trung bình của khoảng là bao nhiêu.

- **Bước 2.2: Tích hợp SHAP ([src/movierating/evaluation/xai.py](../../src/movierating/evaluation/xai.py))**
  - Dùng `shap.TreeExplainer(best_model)`.
  - Xuất biểu đồ **SHAP Summary Plot** trên tập `Test 2025` (`docs/reports/shap_summary.png`) để gắn vào slide báo cáo.
  - Hoàn thiện `explain_single(explainer, X_single_row, top_k=5)` trả về đúng format của `ShapFactor`: `[{"feature": "...", "value": ..., "shap_impact": +0.48}, ...]`, sắp xếp theo `abs(shap_impact)` giảm dần.

- **Bước 2.3: Error Analysis trên Test 2025 ([src/movierating/evaluation/error_analysis.py](../../src/movierating/evaluation/error_analysis.py))**
  - Hoàn thiện `export_top_errors(df_test, output_path, top_n=20)` để lọc 20 phim dự đoán sai lệch lớn nhất trên `imdb_processed` (`split == 'test'`).
  - Phân loại nguyên nhân (ví dụ: phim đạo diễn/diễn viên debut thiếu lịch sử `is_debut_director == 1`, phim bị review-bomb, phim ít vote `100–250`, phim tài liệu/kinh dị có phương sai cao) $\rightarrow$ gửi feedback cho TV3 và đưa vào slide Final.

### Wave 3 — Prospective Live Evaluation (`t₀ = 0` & linh hoạt `T-7`) & Drift Monitoring

- **Bước 3.1: Đánh giá phim mới cuối 2026 ([src/movierating/evaluation/prospective.py](../../src/movierating/evaluation/prospective.py))**
  - Chọn 10–20 phim mới ra rạp/sắp chiếu (cuối 2026), ưu tiên kết hợp cả phim **sắp công chiếu (`T-7`, trước ngày chiếu)** lẫn phim vừa ra rạp (`t₀ = 0`, khi chưa đủ vote IMDb), gọi API dự đoán của TV5 để ghi vào bảng `predictions` (đóng băng `predicted_at` và `as_of_date`, `y_hat`). Đây là cơ chế linh hoạt đã chốt ở Wave 0 giúp chứng minh hệ thống chạy thực tế trước phát hành mà không cần crawl lại dữ liệu cũ.
  - Sau 1–3 tuần (khi phim đạt tối thiểu `MIN_NUM_VOTES = 100`), chạy `evaluate_prospective_predictions(db_conn)` đối chiếu `predictions` với `rating_snapshots` mới nhất từ TV1, xuất bảng **Predicted vs. Actual** (`MAE` thực tế, tỷ lệ rơi vào `confidence_interval`).

- **Bước 3.2: Báo cáo Data Drift ([src/movierating/evaluation/drift.py](../../src/movierating/evaluation/drift.py))**
  - Dùng `scipy.stats.ks_2samp` trong `compute_feature_drift()` so sánh phân bố các biến liên tục thực có trong 33 features (`runtime_minutes`, `director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `director_prev_movies_count`, `cast_top3_prev_movies_sum`) giữa Train (`<= 2023`) và Test/Live (`2025–2026`).

---

> **Cập nhật phạm vi đánh giá chính thức (2026-12-08 — Chốt 1 Config `imdb_processed`):**
> - TV3 & TV4 chỉ đánh giá, giải thích SHAP, bọc Conformal và promote lên MLflow trên **duy nhất 1 cấu hình dữ liệu**: `data/processed/imdb_processed.parquet` / `.csv` (**33 features IMDb sạch**, xem [feature_description.md](../feature_description.md)).
> - **Không cần nghiệm thu Ablation đa nguồn** (`wikidata_extended` / `imdb_akas` / `budget` / `plot_emb` đều nằm ngoài phạm vi đánh giá đợt này).
> - Các lát cắt bắt buộc trong Slice Audit & Error Analysis của TV4: `is_debut_director` (`1` vs `0`), `is_debut_cast` (`1` vs `0`), `eval_num_votes` (`100–999` vs `>= 1000`), và top thể loại `genre_*`.
> - Bằng chứng chất lượng nhãn ngưỡng `MIN_NUM_VOTES = 100` đã có sẵn từ TV2 tại [cohort_threshold_report.md](../reports/cohort_threshold_report.md).

---

## 5. TDD Plan (3-Tier Pipeline Gate)

Các test của TV4 nằm tại [tests/unit/test_metrics_and_gate.py](../../tests/unit/test_metrics_and_gate.py) và [tests/ml_invariants/test_behavioral_smoke.py](../../tests/ml_invariants/test_behavioral_smoke.py) (các hàm chưa triển khai dùng `@pytest.mark.xfail(strict=True, raises=NotImplementedError)`). Gỡ `xfail` sau khi cài đặt và chạy `uv run pytest tests/unit/test_metrics_and_gate.py tests/ml_invariants/test_behavioral_smoke.py -v`:

| ID | Tên Test | Đầu vào giả lập | Kết quả kỳ vọng |
| :--- | :--- | :--- | :--- |
| `T4.1` | `test_metrics_and_model_gate` | `y_true=[5.0, 7.0]`, `y_pred=[5.5, 6.5]`; `val_mae=0.60` vs `0.80` | `mae == 0.5`, `rmse == 0.5`; Gate chấp nhận `0.60` và từ chối `0.82`. |
| `T4.2` | `test_shap_explain_single_matches_prediction` | LGBMRegressor fit trên 60 dòng + 1 dòng `X_single` | Trả về đủ `top_k` dict có key `feature`, `value`, `shap_impact`; tổng SHAP + `expected_value` xấp xỉ `model.predict(row)`. |

---

## 6. Expected Output & Definition of Done (DoD)

| Giai đoạn | Đầu ra cụ thể | Người nghiệm thu |
| :--- | :--- | :--- |
| **Pre-Wave-0** | `metrics.py`, MLflow local setup, `test_evaluation_xai.py` xanh | TV3 |
| **Wave 1** | Khung MLflow logging cho TV3 + Model Gate | TV3 |
| **Wave 2** | Model `Production` trên MLflow + `explain_single()` + Conformal interval + Error Analysis `Test 2025` | TV5, Nhóm |
| **Wave 3** | Bảng kết quả **Prospective Live Evaluation** (10–20 phim mới 2026) + báo cáo Drift | Hội đồng & Nhóm |

---

## 7. Kịch bản bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Làm sao biết mô hình dự đoán thực sự hoạt động với phim mới chứ không phải chỉ khớp số liệu quá khứ?"*
   - **Trả lời:** Nhóm thực hiện 2 lớp kiểm chứng: (1) Temporal Test trên toàn bộ phim năm 2025 chưa từng dùng để train/tune, và (2) Prospective Evaluation — lưu dự đoán cho 10–20 phim mới ra mắt cuối năm 2026 kèm timestamp trước khi có rating, sau đó đối chiếu với điểm thật từ `rating_snapshots`.
2. **Hội đồng hỏi:** *"Tại sao lại trả về khoảng tin cậy (Conformal Prediction) thay vì chỉ 1 điểm số?"*
   - **Trả lời:** Nghệ thuật có độ bất định tự nhiên (nhất là khi đạo diễn/diễn viên là người mới chưa có lịch sử phim trước đó). Conformal Prediction dùng phần dư hiệu chỉnh trên Val 2024 để cung cấp khoảng `[lower, upper]` đảm bảo độ bao phủ 80%, giúp người dùng biết mức độ rủi ro của dự đoán.
3. **Hội đồng hỏi:** *"Hệ thống giải thích kết quả bằng cách nào nếu nhà phát hành hỏi 'tại sao phim này chỉ được 5.9 điểm'?"*
   - **Trả lời:** Hệ thống dùng `TreeExplainer` của SHAP cho từng dự đoán đơn lẻ, tách riêng mức đóng góp cộng/trừ của Top 5 yếu tố trong 33 đặc trưng (như lịch sử đạo diễn, lịch sử top-3 diễn viên, thời lượng, thể loại) và hiển thị trực tiếp trên giao diện Web UI.
4. **Hội đồng hỏi:** *"Vai trò của MLflow trong dự án này là gì?"*
   - **Trả lời:** MLflow lưu vết toàn bộ thí nghiệm (tránh cảnh quên tham số của model tốt nhất) và đóng vai trò Model Registry có Model Gate: chỉ model vượt baseline mới được gắn nhãn `Production` để FastAPI của TV5 tự động tải về.
