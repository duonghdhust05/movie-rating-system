# Playbook TV3 — EDA & Predictive Modeling

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả yêu cầu:** [SRS.md §4.3 & §5](../SRS.md) | **Từ điển 92 Features:** [FEATURE_DICTIONARY.md](../FEATURE_DICTIONARY.md)
> **Nhánh Git gợi ý:** `feat/tv3-eda-modeling`
> **Thư mục sở hữu:** [src/movierating/modeling/](../../src/movierating/modeling/)

---

## 1. High-Level — Vai trò & Tầm quan trọng của bạn

Bạn là **kiến trúc sư bộ não dự đoán (Model Builder)**. Nhiệm vụ của bạn không phải chạy bừa một mô hình trong notebook rời rạc, mà là: (1) thực hiện EDA chuyên sâu trên tập phim 2015–2025 để hiểu rõ quy luật dữ liệu, và (2) huấn luyện, so sánh có hệ thống từ các mô hình Baseline đơn giản đến Gradient Boosting (LightGBM/CatBoost/XGBoost) + Text Embeddings.

- **Bạn nhận từ ai:**
  - Wave 1 (sớm): Nhận `data/sample/sample_1000.parquet` và bảng IMDb TSV trực tiếp từ **TV1** để làm EDA + Baseline trước (không cần chờ TV2 xong Wikipedia).
  - Wave 2: Nhận `data/processed/feature_table.parquet` sạch từ **TV2**.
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
   - Với dữ liệu dạng bảng (Tabular) có nhiều giá trị thiếu (`Null` ở cột `budget` hoặc đạo diễn mới), **LightGBM** và **CatBoost** là tiêu chuẩn hiện đại (2026–2027): tốc độ huấn luyện nhanh gấp nhiều lần Random Forest, xử lý tự nhiên giá trị thiếu (`NaN`), và đạt độ chính xác vượt trội.
4. **Ablation Study (Thí nghiệm bóc tách):** Thay vì ném tất cả 50 cột vào rồi nói *"model đạt MAE 0.58"*, bạn chạy 4 thí nghiệm tăng dần:
   - *(1) Mean Baseline* $\rightarrow$ *(2) Chỉ IMDb cơ bản* $\rightarrow$ *(3) + Lịch sử đạo diễn/diễn viên & Budget* $\rightarrow$ *(4) + Text Embeddings từ Plot*.
   - Nhờ vậy, bạn chứng minh được rõ ràng **việc thu thập Wikipedia và làm feature engineering thực sự giúp giảm sai số bao nhiêu %**.

---

## 3. Bắt đầu ngay TRƯỚC buổi họp Wave 0 (Pre-Wave-0 Self-Start)

Các file khung trong `src/movierating/modeling/` đã tạo sẵn. Bạn có thể làm **4 việc này ngay hôm nay** trước buổi họp chốt Wave 0:

1. **Hoàn thiện `split_by_year()` và `train_lgbm_baseline()` trong [src/movierating/modeling/train.py](../../src/movierating/modeling/train.py):** Viết sẵn khung nhận DataFrame có `release_year` và `target_rating`.
2. **Cài đặt 2 baseline trong [src/movierating/modeling/baselines.py](../../src/movierating/modeling/baselines.py):** `GenreMeanBaseline` và `train_random_forest_baseline()`.
3. **Mở [tests/ml_invariants/test_behavioral_smoke.py](../../tests/ml_invariants/test_behavioral_smoke.py)**, gỡ `@pytest.mark.xfail(...)` sau khi cài đặt và chạy `uv run pytest tests/ml_invariants/test_behavioral_smoke.py -v` theo chuẩn 3-Tier Pipeline Gate.
4. **Chuẩn bị hàm vẽ biểu đồ trong [src/movierating/modeling/eda.py](../../src/movierating/modeling/eda.py)** xuất tự động các ảnh PNG vào `docs/reports/`.

---

## 4. Low-Level Step-by-Step Guide (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Wave 3)

### Wave 1 — EDA & Baseline trên IMDb TSV (Không chờ TV2 xong Wikipedia)

- **Bước 1.1: Chạy EDA trên tập IMDb TSV ([src/movierating/modeling/eda.py](../../src/movierating/modeling/eda.py))**
  - Đọc `movies_raw` + `rating_snapshots` (hoặc `data/sample/sample_1000.parquet`).
  - Xuất 4 biểu đồ chuẩn (lưu PNG vào `docs/reports/eda_*.png` để gắn vào slide & Streamlit Tab 2):
    1. Phân bố `averageRating` (histogram) với nhóm `num_votes >= 100` vs `< 100`.
    2. Điểm trung bình theo 26 thể loại (ví dụ: Documentary/Animation so với Horror/Action).
    3. Xu hướng điểm trung bình theo năm 2015–2025 (kiểm tra xem phân bố điểm có bị dịch chuyển theo thời gian không).
    4. Ma trận tương quan của các biến hợp lệ tại `t₀`.

- **Bước 1.2: Xây dựng 3 Baseline chuẩn ([src/movierating/modeling/baselines.py](../../src/movierating/modeling/baselines.py))**
  - Baseline 1 — `GenreMeanBaseline`: Dự đoán điểm bằng trung bình của thể loại chính trong tập `train <= 2023`.
  - Baseline 2 — `RandomForestBaseline`: `RandomForestRegressor(n_estimators=200, max_features=0.2, min_samples_leaf=5, random_state=42)` (nhớ `SimpleImputer` nếu có `NaN`).
  - Baseline 3 — `BasicLGBM`: `LGBMRegressor(random_state=42)` chỉ dùng các cột IMDb cơ bản (`runtime_minutes`, `genres`, `release_year`).
  - Log toàn bộ metrics (`val_mae`, `val_rmse`) lên MLflow (phối hợp với TV4).

### Wave 2 — Full Modeling, Ablation Study & Optuna Tuning

- **Bước 2.1: Huấn luyện & So sánh 4 họ mô hình ([src/movierating/modeling/train.py](../../src/movierating/modeling/train.py))**
  - Đọc `data/processed/feature_table.parquet` từ TV2.
  - Xác nhận tách đúng `X_train, y_train` (`split == 'train'`), `X_val, y_val` (`split == 'val'`), và **giữ riêng `test` (`2025`)**.
  - Chạy lần lượt 4 thuật toán: `RandomForestRegressor`, `LGBMRegressor`, `XGBRegressor`, `CatBoostRegressor`.
  - Xuất bảng so sánh vào `docs/reports/model_comparison.csv`:

| Model | Val MAE (2024) | Val RMSE (2024) | Train Time (s) |
| :--- | :--- | :--- | :--- |
| Genre Mean Baseline | ... | ... | ... |
| Random Forest Baseline | ... | ... | ... |
| LightGBM | ... | ... | ... |
| CatBoost | ... | ... | ... |

- **Bước 2.2: Chạy Ablation Study ([src/movierating/modeling/ablation.py](../../src/movierating/modeling/ablation.py))**
  - Dùng thuật toán tốt nhất (LightGBM hoặc CatBoost) chạy 4 tổ hợp cột:
    - Config A: Chỉ IMDb metadata (`runtime_minutes`, `genres`, `release_month`).
    - Config B: Config A + Historical Cast/Crew `as-of t₀`.
    - Config C: Config B + Budget & Country/Company (từ Wikipedia/Wikidata).
    - Config D: Config C + Plot Text Embeddings (`plot_emb_0..15`).
  - Lưu bảng kết quả vào `docs/reports/ablation_study.csv` để chứng minh từng nhóm feature đều có đóng góp đo được.

- **Bước 2.3: Tinh chỉnh tham số bằng Optuna ([src/movierating/modeling/tune.py](../../src/movierating/modeling/tune.py))**
  - Dùng `optuna` chạy 30–50 trials tối ưu `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, `subsample` **CHỈ TRÊN `Val 2024`**.
  - Train lại mô hình tốt nhất trên `Train + Val (<= 2024)` (sau khi đã chốt hyperparameters) rồi lưu artifact vào `models/best_model.joblib` và đẩy run lên MLflow cho TV4.

### Wave 3 — Cải tiến theo Error Analysis & Kiểm thử độ nhạy (Đã chốt ở Wave 0)
- **Bước 3.1:** Nhận danh sách 20 phim dự đoán lệch nhất trên tập `Test 2025` từ **TV4** (ví dụ hay đoán hụt phim tài liệu hoặc phim thiếu budget), phối hợp với TV2 bổ sung feature hoặc điều chỉnh `sample_weight` nếu cần.
- **Bước 3.2: Cơ chế linh hoạt theo quyết định Wave 0:**
  - **Chứng minh ngưỡng `MIN_NUM_VOTES = 100` & Thử nghiệm độ nhạy:** Từ Wave 1, biểu đồ EDA #1 (`num_votes >= 100` vs `< 100`) đóng vai trò bằng chứng định lượng bảo vệ lựa chọn ngưỡng `100`. Ở Wave 2/3, trên tập **`Val 2024`** (vẫn khóa chặt `Test 2025`), TV3 có thể chạy thêm 1 thí nghiệm phụ so sánh model train thường với model dùng `sample_weight = log1p(num_votes)` (tính từ metadata ngoài `X`, **không** đưa `num_votes` vào feature) để xem có cải thiện MAE trên các phim phổ biến hay không.
  - **Tái chạy Ablation nếu TV1 bật TMDB Fallback:** Nếu ở cuối Wave 2 / Wave 3 TV1 bổ sung được dữ liệu `budget` từ TMDB fallback, TV3 chỉ cần chạy lại nhanh **Config C** trong `ablation.py` và log lên MLflow để đo mức cải thiện MAE trước/sau khi bổ sung nguồn dữ liệu.

---

> **Cập nhật bàn giao mới nhất từ TV1 & TV2 (2026-12-05 — ADR-0001):**
> - Dữ liệu thật `feature_table.parquet` gồm **`54.456` phim** (`42.654` train / `5.056` val 2024 / `4.278` test 2025 / `2.468` prospective).
> - **Mốc Baseline LGBM thực tế trên `Val 2024` (66 features lõi):** `MAE = 0.7925`, `RMSE = 1.0620`, `R² = 0.4335` (slice có budget `0.660` vs thiếu budget `0.797`).
> - **Cảnh báo cột `release_month` cũ:** Trong `feature_table.parquet` bản lõi, cột `release_month` chỉ có giá trị `12.0` (`6.005` phim đã crawl) hoặc `NaN` (proxy thiên lệch chọn mẫu). Khi chạy Ablation, hãy ưu tiên dùng cột `wd_release_month` thật (`P577 MIN`) từ `WikidataExtendedFeatureBlock`.
> - **Báo cáo Ablation tham khảo sẵn:** [ablation_imdb_akas_val2024.json](../reports/ablation_imdb_akas_val2024.json) và [ablation_wikidata_extended_val2024.json](../reports/ablation_wikidata_extended_val2024.json) (Wikidata sạch + AKAs sạch giúp giảm `-1.55%` MAE trên Matched-Coverage và `-8.2%` ở slice có budget; mặc định giữ `include_count_features=False` và `include_distributor_features=False` để chống proxy leakage).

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
| **Wave 1** | Bộ biểu đồ EDA 2015–2025 (`docs/reports/eda_*.png`) + Baseline trên IMDb TSV | Nhóm & TV4 |
| **Wave 2** | `model_comparison.csv` + `ablation_study.csv` + `models/best_model.joblib` logged lên MLflow | TV4 |
| **Wave 3** | Model tinh chỉnh sau Error Analysis (nếu có cải thiện) | TV4, TV5 |

---

## 7. Kịch bản bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm lại chia train/test theo năm (2023 / 2024 / 2025) thay vì K-Fold Cross-Validation ngẫu nhiên?"*
   - **Trả lời:** Vì bài toán thực tế là dự đoán phim *tương lai* từ dữ liệu *quá khứ*. Nếu chia ngẫu nhiên, phim năm 2025 lọt vào tập train sẽ vô tình cung cấp thông tin xu hướng thị trường và điểm diễn viên tương lai cho phim năm 2018. Temporal Split phản ánh đúng hiệu năng khi triển khai thật.
2. **Hội đồng hỏi:** *"Tại sao nhóm ưu tiên LightGBM/CatBoost và metric MAE?"*
   - **Trả lời:** LightGBM/CatBoost xử lý tự nhiên giá trị thiếu (khi phim chưa công bố budget), tốc độ huấn luyện nhanh và thường vượt trội trên dữ liệu bảng; còn MAE đo trực tiếp độ lệch trung bình theo thang điểm 10 của IMDb nên rất dễ diễn giải cho người dùng.
3. **Hội đồng hỏi:** *"Làm sao chứng minh việc crawl thêm Wikipedia và làm Text Embedding có tác dụng thật?"*
   - **Trả lời:** Nhóm đã chạy Ablation Study tăng dần 4 cấu hình từ metadata IMDb cơ bản đến khi cộng thêm Wikipedia budget và plot embeddings, cho thấy mức giảm MAE rõ rệt trên tập Validation 2024.
4. **Hội đồng hỏi:** *"Nhóm có bị overfit tập Test 2025 khi tối ưu tham số Optuna không?"*
   - **Trả lời:** Không, toàn bộ Optuna tuning chỉ đánh giá trên tập Validation 2024; tập Test 2025 được khóa kín và chỉ chấm điểm một lần duy nhất ở bước đánh giá cuối cùng.
