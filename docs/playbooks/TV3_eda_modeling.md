# Playbook TV3 — EDA & Predictive Modeling

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả yêu cầu:** [SRS.md §4.3 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md) | **Chứng minh ngưỡng `>= 100` (TV2):** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)
> **Nhánh Git gợi ý:** `feat/tv3-eda-modeling`
> **Thư mục sở hữu:** [src/movierating/modeling/](../../src/movierating/modeling/)

---

## 1. High-Level — Vai trò & Tầm quan trọng của bạn

Bạn là **kiến trúc sư bộ não dự đoán (Model Builder)**. Nhiệm vụ của bạn không phải chạy bừa một mô hình trong notebook rời rạc, mà là: (1) thực hiện EDA chuyên sâu trên tập phim sạch 2015–2025 (`imdb_processed`), và (2) huấn luyện, so sánh có hệ thống từ Baseline đơn giản đến Gradient Boosting (LightGBM/CatBoost/XGBoost) + tinh chỉnh siêu tham số trên **1 cấu hình dữ liệu chuẩn duy nhất (33 features IMDb sạch)** để đạt hiệu năng tối ưu trong quỹ thời gian hiện có.

- **Bạn nhận từ ai:**
  - Nhận trực tiếp bộ dữ liệu đã xử lý hoàn chỉnh từ **TV2**: `data/processed/imdb_processed.parquet` (và bản `.csv` tương đương — **54,456 dòng × 38 cột**: 5 cột metadata + **33 cột feature IMDb sạch**, xem [feature_description.md](../feature_description.md)).
  - Nhận sẵn báo cáo chứng minh ngưỡng `MIN_NUM_VOTES = 100` từ **TV2** ([cohort_threshold_report.md](../reports/cohort_threshold_report.md)) — TV3 **không cần** đọc ngược raw DB hay tự chứng minh lại ngưỡng cắt `< 100`.
- **Phạm vi đã chốt (Scope Lock — 2026-12-08):**
  - **Chỉ chạy duy nhất 1 config** trên bộ 33 features của `imdb_processed.parquet` / `.csv`.
  - **Không chạy Ablation Study nhiều cấu hình** (bỏ Config A/B/C/D, không gộp thêm Wikipedia/Wikidata/AKAs/Plot Embeddings) để tập trung toàn lực vào EDA, so sánh họ mô hình và tối ưu model thật chỉn chu.
- **Bạn giao cho ai:**
  1. Giao **các lần chạy thí nghiệm (experiment runs)** + **Best Model Artifact** (`models/best_model.joblib`) cho **TV4** chấm điểm sâu, chạy SHAP, bọc Conformal Prediction và đăng ký Production trên MLflow.
  2. Giao **bộ biểu đồ EDA 2015–2025** (`docs/reports/eda_*.png`) cho cả nhóm và cho Tab Analytics của **TV5**.
- **Nếu bạn làm sai, dự án gãy ở đâu?**
  - Nếu bạn chia train/test ngẫu nhiên (`train_test_split`): mô hình sẽ học trộm xu hướng năm 2025 để đoán phim năm 2018 $\rightarrow$ sai phương pháp luận.
  - Nếu bạn chỉnh tham số (tuning) trên tập `Test 2025`: kết quả test mất tính khách quan, dễ bị hội đồng bắt bẻ.

---

## 2. Kiến thức chuyên môn cốt lõi (Zero-to-One)

1. **EDA (Exploratory Data Analysis) — Khám phá dữ liệu có mục đích:** Không vẽ biểu đồ cho đẹp mà để trả lời câu hỏi thiết kế model: thể loại nào có điểm trung bình cao hơn? Xu hướng điểm theo năm có bị trôi (shift) không? Những biến hợp lệ tại `t₀` tương quan ra sao với `averageRating`?
2. **Temporal Split (Chia tập theo thời gian):**
   - `Train (<= 2023)`: dùng để mô hình học.
   - `Validation (2024)`: dùng để chọn thuật toán tốt nhất và tinh chỉnh tham số (Optuna).
   - `Test (2025)`: **khóa chặt**, chỉ mang ra chấm điểm đúng 1 lần sau khi chốt xong hết để báo cáo trung thực.
3. **Gradient Boosting (LightGBM / CatBoost / XGBoost) vs Random Forest:**
   - Với dữ liệu dạng bảng (Tabular) có giá trị thiếu có chủ đích (`NaN` ở `runtime_minutes` 1.31% và đặc biệt ở lịch sử đạo diễn/diễn viên mới: `director_prev_avg_rating` 61.63%, `cast_top3_prev_avg_rating` 30.73%), **LightGBM** và **CatBoost** là lựa chọn hàng đầu: huấn luyện nhanh, xử lý tự nhiên giá trị thiếu (`NaN`) kết hợp cùng cờ `is_debut_director` / `is_debut_cast`, và đạt độ chính xác vượt trội.
4. **Single-Config Benchmarking (So sánh có hệ thống trên 1 cấu hình chốt):**
   - Thay vì dàn trải chạy nhiều cấu hình dữ liệu khác nhau, toàn bộ các mô hình đều chạy công bằng trên cùng 1 tập 33 features (`imdb_processed`): `GenreMeanBaseline` $\rightarrow$ `RandomForest` $\rightarrow$ `LightGBM` / `XGBoost` / `CatBoost` $\rightarrow$ `Optuna Tuned Best Model`.
   - Mức đóng góp của từng nhóm đặc trưng (`runtime_minutes`, 26 `genre_*`, 6 `history_features`) sẽ được giải trình trực tiếp thông qua **Feature Importance** và **SHAP Summary Plot** (phối hợp TV4).

---

## 3. Bắt đầu ngay TRƯỚC buổi họp Wave 0 (Pre-Wave-0 Self-Start)

Các file khung trong `src/movierating/modeling/` đã tạo sẵn. Bạn có thể làm **4 việc này ngay hôm nay** trước buổi họp chốt Wave 0:

1. **Hoàn thiện `split_by_year()` và `train_lgbm_baseline()` trong [src/movierating/modeling/train.py](../../src/movierating/modeling/train.py):** Viết sẵn khung nhận DataFrame có `release_year` và `target_rating`.
2. **Cài đặt 2 baseline trong [src/movierating/modeling/baselines.py](../../src/movierating/modeling/baselines.py):** `GenreMeanBaseline` và `train_random_forest_baseline()`.
3. **Mở [tests/ml_invariants/test_behavioral_smoke.py](../../tests/ml_invariants/test_behavioral_smoke.py)**, gỡ `@pytest.mark.xfail(...)` sau khi cài đặt và chạy `uv run pytest tests/ml_invariants/test_behavioral_smoke.py -v` theo chuẩn 3-Tier Pipeline Gate.
4. **Chuẩn bị hàm vẽ biểu đồ trong [src/movierating/modeling/eda.py](../../src/movierating/modeling/eda.py)** xuất tự động các ảnh PNG vào `docs/reports/`.

---

## 4. Low-Level Step-by-Step Guide (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Wave 3)

### Wave 1 — EDA & Baselines trên `imdb_processed` (33 Features)

- **Bước 1.1: Chạy EDA trên tập sạch `imdb_processed.parquet` ([src/movierating/modeling/eda.py](../../src/movierating/modeling/eda.py))**
  - Đọc trực tiếp `data/processed/imdb_processed.parquet` (hoặc `imdb_processed.csv`). *(Phần chứng minh ngưỡng `numVotes >= 100` vs `< 100` đã do TV2 hoàn tất tại [cohort_threshold_report.md](../reports/cohort_threshold_report.md) — TV3 dẫn chiếu lại, không cần làm trùng.)*
  - Xuất 4 biểu đồ chuẩn (lưu PNG vào `docs/reports/eda_*.png` để gắn vào slide & Streamlit Tab 2):
    1. Phân bố `target_rating` tổng thể và so sánh theo lát cắt `eval_num_votes` (`100–999` vs `>= 1000`).
    2. Điểm trung bình theo các thể loại chính (`genre_*`, ví dụ: Documentary/Animation so với Horror/Action).
    3. Xu hướng điểm trung bình theo năm 2015–2025 (kiểm tra xem phân bố điểm có bị dịch chuyển theo thời gian không).
    4. Quan hệ & ma trận tương quan giữa các biến số hợp lệ tại `t₀` (`runtime_minutes`, `director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `is_debut_director`, `is_debut_cast`) với `target_rating`.

- **Bước 1.2: Xây dựng 3 Baseline chuẩn ([src/movierating/modeling/baselines.py](../../src/movierating/modeling/baselines.py))**
  - Dùng `extract_feature_matrix(df)` từ `movierating.preparation.cohort` để tách đúng 33 cột `X` sạch và đảm bảo không lọt leakage.
  - Baseline 1 — `GenreMeanBaseline`: Dự đoán điểm bằng trung bình của thể loại chính trong tập `train <= 2023`.
  - Baseline 2 — `RandomForestBaseline`: `Pipeline([SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=200, max_features=0.2, min_samples_leaf=5, random_state=42)])` (chỉ fit `SimpleImputer` trên `train`).
  - Baseline 3 — `BasicLGBM`: `LGBMRegressor(random_state=42)` chạy mặc định trên bộ 33 features của `imdb_processed`.
  - Log toàn bộ metrics (`val_mae`, `val_rmse`, `val_r2`) lên MLflow (phối hợp với TV4).

### Wave 2 — Model Comparison & Optuna Tuning (1 Config Duy Nhất — Không chạy Ablation)

- **Bước 2.1: Huấn luyện & So sánh 4 họ mô hình ([src/movierating/modeling/train.py](../../src/movierating/modeling/train.py))**
  - Đọc `data/processed/imdb_processed.parquet` (33 features IMDb sạch).
  - Xác nhận tách đúng `X_train, y_train` (`split == 'train'`), `X_val, y_val` (`split == 'val'`), và **khóa chặt `test` (`2025`)**.
  - Chạy lần lượt 4 thuật toán trên **cùng 1 config 33 features**: `RandomForestRegressor`, `LGBMRegressor`, `XGBRegressor`, `CatBoostRegressor`.
  - Xuất bảng so sánh vào `docs/reports/model_comparison.csv`:

| Model (33 IMDb Features) | Val MAE (2024) | Val RMSE (2024) | Val R² (2024) | Train Time (s) |
| :--- | :--- | :--- | :--- | :--- |
| Genre Mean Baseline | ... | ... | ... | ... |
| Random Forest Baseline | ... | ... | ... | ... |
| LightGBM | ... | ... | ... | ... |
| XGBoost | ... | ... | ... | ... |
| CatBoost | ... | ... | ... | ... |

- **Bước 2.2: Tinh chỉnh tham số bằng Optuna ([src/movierating/modeling/tune.py](../../src/movierating/modeling/tune.py))**
  - *(Ghi chú phạm vi: Bỏ hoàn toàn `ablation.py` đa config A/B/C/D theo quyết định chốt 1 config duy nhất ngày 2026-12-08.)*
  - Chọn họ mô hình tốt nhất từ Bước 2.1, dùng `optuna` chạy 30–50 trials tối ưu `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree` **CHỈ TRÊN `Val 2024`**.
  - Train lại mô hình tốt nhất trên `Train + Val (<= 2024)` (hoặc giữ riêng bản fit `Train <= 2023` nếu TV4 cần calibrate Conformal trên `Val 2024` — thống nhất 2 artifact rõ ràng với TV4), lưu vào `models/best_model.joblib` và đẩy run lên MLflow cho TV4.

### Wave 3 — Cải tiến theo Error Analysis & Thử nghiệm `sample_weight` (Tùy chọn)
- **Bước 3.1:** Nhận danh sách 20 phim dự đoán lệch nhất trên tập `Test 2025` từ **TV4** (tập trung vào nhóm `is_debut_director == 1`, `is_debut_cast == 1`, phim ít vote `100–250`, hoặc thể loại có phương sai lớn như Documentary/Horror) để rà soát lỗi mô hình.
- **Bước 3.2 (Tùy chọn nếu còn thời gian):** Trên tập **`Val 2024`** (khóa chặt `Test 2025`), thử so sánh model train thường với model dùng `sample_weight = log1p(eval_num_votes)` (tính từ metadata ngoài `X`, **không** đưa `eval_num_votes` vào `X`) để kiểm tra xem có giảm MAE trên nhóm phim phổ biến `>= 1000` votes hay không.

---

> **Cập nhật bàn giao chính thức từ TV2 (2026-12-08 — Chốt 1 Config Duy Nhất):**
> - Dữ liệu bàn giao chuẩn: **`data/processed/imdb_processed.parquet`** (1.10 MB) và **`data/processed/imdb_processed.csv`** (5.85 MB) gồm **`54,456` phim** (`42,654` train / `5,056` val 2024 / `4,278` test 2025 / `2,468` prospective) × **38 cột** (5 metadata + **33 features IMDb sạch**).
> - Tài liệu mô tả đầy đủ 33 cột: [feature_description.md](../feature_description.md).
> - Bằng chứng định lượng ngưỡng `MIN_NUM_VOTES = 100`: [cohort_threshold_report.md](../reports/cohort_threshold_report.md) và [cohort_threshold_audit.png](../reports/cohort_threshold_audit.png).
> - **Không chạy `ablation.py` đa cấu hình**; toàn bộ thí nghiệm của TV3 và đánh giá của TV4 khóa chặt trên bộ 33 features này.

---

## 5. TDD Plan (3-Tier Pipeline Gate)

Các test modeling hiện nằm trong [tests/ml_invariants/test_behavioral_smoke.py](../../tests/ml_invariants/test_behavioral_smoke.py) (đang đánh dấu `@pytest.mark.xfail(strict=True, raises=NotImplementedError)` cho các hàm chưa cài). Khi hoàn thiện `split_by_year`, `GenreMeanBaseline`, `train_lgbm_baseline`, hãy gỡ `xfail`, bổ sung unit test mới trong `tests/unit/` và chạy `uv run pytest tests/ -v`:

| ID | Tên Test | Đầu vào giả lập | Kết quả kỳ vọng |
| :--- | :--- | :--- | :--- |
| `T3.1` | `test_temporal_split_strictly_ordered` | DataFrame có các năm `2021..2026` | Không có `tconst` trùng giữa train/val/test; `max(train_year) <= 2023`, `val == 2024`, `test == 2025`. |
| `T3.2` | `test_lgbm_beats_mean_baseline_on_synthetic_data` | Dữ liệu giả 120 dòng có quy luật `rating = 4 + 0.025*runtime` | Dự đoán không có `NaN`, `val_mae` của LightGBM thấp hơn Mean Baseline, save/load `joblib` cho kết quả khớp tuyệt đối. |

---

## 6. Expected Output & Definition of Done (DoD)

| Giai đoạn | Đầu ra cụ thể | Người nghiệm thu |
| :--- | :--- | :--- |
| **Pre-Wave-0** | `train.py`, `baselines.py` khung chuẩn + `test_modeling.py` chạy xanh | TV4 |
| **Wave 1** | Bộ biểu đồ EDA 2015–2025 (`docs/reports/eda_*.png`) + 3 Baselines trên `imdb_processed` | Nhóm & TV4 |
| **Wave 2** | `model_comparison.csv` (4 họ mô hình trên 33 features) + `models/best_model.joblib` sau Optuna logged lên MLflow | TV4 |
| **Wave 3** | Model tinh chỉnh sau Error Analysis / `sample_weight` (nếu có cải thiện trên `Val 2024`) | TV4, TV5 |

---

## 7. Kịch bản bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm lại chia train/test theo năm (2023 / 2024 / 2025) thay vì K-Fold Cross-Validation ngẫu nhiên?"*
   - **Trả lời:** Vì bài toán thực tế là dự đoán phim *tương lai* từ dữ liệu *quá khứ*. Nếu chia ngẫu nhiên, phim năm 2025 lọt vào tập train sẽ vô tình cung cấp thông tin xu hướng thị trường và điểm diễn viên tương lai cho phim năm 2018. Temporal Split phản ánh đúng hiệu năng khi triển khai thật.
2. **Hội đồng hỏi:** *"Tại sao nhóm ưu tiên LightGBM/CatBoost và metric MAE?"*
   - **Trả lời:** LightGBM/CatBoost xử lý tự nhiên giá trị thiếu có chủ đích (như đạo diễn/diễn viên mới chưa có lịch sử phim trước đó), tốc độ huấn luyện nhanh và vượt trội trên dữ liệu bảng; còn MAE đo trực tiếp độ lệch trung bình theo thang điểm 10 của IMDb nên rất dễ diễn giải.
3. **Hội đồng hỏi:** *"Tại sao nhóm chốt 1 cấu hình 33 features IMDb thay vì làm Ablation nhiều nguồn?"*
   - **Trả lời:** Bộ 33 features trong `imdb_processed` đảm bảo 100% độ phủ đồng nhất trên toàn bộ 54,456 phim (không bị thiên lệch chọn mẫu như nguồn crawl ngoài chỉ phủ một phần), hoàn toàn sạch về `as-of t₀`, giúp so sánh công bằng các họ mô hình và phân tích đóng góp từng nhóm đặc trưng (`runtime`, `genres`, `history_features`) rõ ràng qua SHAP.
4. **Hội đồng hỏi:** *"Nhóm có bị overfit tập Test 2025 khi tối ưu tham số Optuna không?"*
   - **Trả lời:** Không, toàn bộ Optuna tuning chỉ đánh giá trên tập Validation 2024; tập Test 2025 được khóa kín và chỉ chấm điểm một lần duy nhất ở bước đánh giá cuối cùng.
