# Playbook & WBS TV3 — EDA & Predictive Modeling (1-Config IMDb 33 Features)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v2.0:** [SRS.md §4.3 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md) | **Audit ngưỡng `>= 100` (TV2):** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)  
> **Nhánh Git:** `feat/tv3-eda-modeling`  
> **Thư mục sở hữu:** [src/movierating/modeling/](../../src/movierating/modeling/)  
> **Phạm vi v2.0 (2026-12-08):** Chỉ chạy **1 cấu hình duy nhất** trên `data/processed/imdb_processed.parquet` (54,456 dòng × 33 features IMDb sạch). **Không chạy Ablation đa config** (`ablation.py` đã lưu trữ tại `expired/src/movierating/modeling/ablation.py`).

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **Data Scientist / ML Modeler**:
- **Nhận từ TV2:** `data/processed/imdb_processed.parquet` & `.csv` (**54,456 phim**: `42,654` train / `5,056` val 2024 / `4,278` test 2025 / `2,468` prospective), kèm [feature_description.md](../feature_description.md) và [cohort_threshold_report.md](../reports/cohort_threshold_report.md).
- **Nhận từ TV4 (Wave 1 — Priority 1):** `compute_regression_metrics()` trong [metrics.py](../../src/movierating/evaluation/metrics.py) và `setup_mlflow()` / `log_model_run()` trong [registry.py](../../src/movierating/evaluation/registry.py) để chấm điểm và log MLflow thống nhất.
- **Bàn giao cho TV4 & TV5:**
  1. 4 biểu đồ EDA (`docs/reports/eda_*.png`) + bảng so sánh mô hình (`docs/reports/model_comparison.csv`) cho Tab 2 Streamlit (TV5) và báo cáo.
  2. Toàn bộ MLflow experiment runs + 2 model artifact chốt sau Optuna: bản **`Train`-fitted** (để TV4 calibrate Conformal 80% trên `Val 2024` không overfit) và **`models/best_model.joblib`**.
- **Ràng buộc bắt buộc:**
  - Tuyệt đối dùng `extract_feature_matrix(df)` từ [cohort.py](../../src/movierating/preparation/cohort.py) để lấy đúng 33 cột `X` sạch (`NFR-ML-02`).
  - **Khóa chặt `split == 'test'` (năm 2025):** Không dùng `Test 2025` cho EDA chọn biến, so sánh mô hình hay Optuna tuning (`NFR-ML-02`).

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v2.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Phụ thuộc / Handoff | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`W3.1`** | **EDA 2015–2025 trên tập sạch `imdb_processed`:** Xuất tự động 4 biểu đồ PNG vào `docs/reports/eda_*.png`: (1) phân bố `target_rating` theo lát cắt `eval_num_votes` (`100–999` vs `>= 1000`), (2) điểm TB theo các thể loại chính `genre_*`, (3) xu hướng điểm 2015–2025, (4) tương quan & phân bố các biến số `t₀` (`runtime_minutes`, `director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `is_debut_*`). *(Dẫn chiếu `cohort_threshold_report.md` của TV2 cho ngưỡng `< 100`.)* | `FR-ML-01`, `NFR-MT-01` | [eda.py](../../src/movierating/modeling/eda.py) | Sinh đủ 4 file `docs/reports/eda_*.png` rõ nét, không lỗi; hiển thị tự động trên Tab 2 UI TV5. | Đọc `imdb_processed.parquet` (TV2) → giao TV5 | `Ready` |
| **`W3.2`** | **Temporal Split & 3 Baselines chuẩn:** Cài đặt `split_by_year()` (`<=2023` train, `2024` val, `2025` test) và 3 baseline trên đúng 33 features: `GenreMeanBaseline`, `RandomForestBaseline` (bọc `Pipeline([SimpleImputer(strategy="median"), RandomForestRegressor(...)])` chỉ fit `train`), và `BasicLGBM` mặc định (`random_state=42`). | `FR-ML-02`, `NFR-ML-02`, `NFR-RL-04`, `NFR-MT-02` | [baselines.py](../../src/movierating/modeling/baselines.py), [train.py](../../src/movierating/modeling/train.py) | Gỡ `@pytest.mark.xfail` ở `test_temporal_split_strictly_ordered` & `test_lgbm_beats_mean_baseline_on_synthetic_data`; thêm unit tests cho `GenreMeanBaseline` & `RandomForestBaseline`. | Mở khóa Gate 2A | `Ready` |
| **`W3.3`** | **Benchmark 4 họ mô hình (1 Config 33 Features):** Train & so sánh công bằng `RandomForestRegressor`, `LGBMRegressor`, `XGBRegressor`, `CatBoostRegressor` cùng `GenreMeanBaseline` trên `Val 2024` dùng `compute_regression_metrics()` (TV4); log toàn bộ runs lên MLflow; xuất `docs/reports/model_comparison.csv` (`model`, `val_mae`, `val_rmse`, `val_r2`, `within_0_5_pct`, `within_1_0_pct`, `train_time_s`). | `FR-ML-03`, `NFR-ML-01`, `NFR-ML-02`, `NFR-RL-04`, `NFR-OB-01` | [train.py](../../src/movierating/modeling/train.py), `docs/reports/model_comparison.csv` | Đủ 5 dòng mô hình; mô hình tốt nhất giảm `Val 2024 MAE >= 5.0%` so với `GenreMeanBaseline`; toàn bộ run có trên MLflow UI. | Cần `W4.1` (`metrics.py`, `registry.py`) từ TV4 | `Ready (chờ W4.1)` |
| **`W3.4`** | **Optuna Tuning & Model Freeze (`Val 2024` only):** Chạy `>= 30` trials tối ưu siêu tham số cho họ mô hình tốt nhất **chỉ trên `Val 2024`** (`random_state=42`); lưu 2 artifact rõ ràng: bản `Train`-fitted (cho Conformal calibration của TV4 trên `Val 2024`) và `models/best_model.joblib`; log lên MLflow. | `FR-ML-04`, `NFR-ML-01`, `NFR-RL-04`, `NFR-OB-01` | [tune.py](../../src/movierating/modeling/tune.py), `models/best_model.joblib` | Tái lập được theo seed; `joblib.load()` khớp dự đoán `atol=1e-12`; vượt `GenreMeanBaseline >= 5%` trên `Val 2024`. | Bàn giao TV4 (Gate 2B) | `Planned (sau W3.3)` |
| **`W3.5`** | *(Tùy chọn Wave 3 — Error Analysis & `sample_weight`)* Nhận Top-20 lỗi `Test 2025` từ TV4; chạy thí nghiệm phụ trên `Val 2024` so sánh train thường vs `sample_weight = log1p(eval_num_votes)` (tính từ metadata ngoài `X`). | `FR-ML-03`, `NFR-ML-02` | [train.py](../../src/movierating/modeling/train.py) | Chỉ giữ nếu cải thiện thực tế trên `Val 2024`; không đưa `eval_num_votes` vào `X`. | Phối hợp TV4 Wave 3 | `Optional` |

---

## 3. Lưu ý Kỹ thuật & Lệnh Kiểm thử

- **Xử lý 3 cột có `NaN` có chủ đích** (`runtime_minutes`: 1.31%, `director_prev_avg_rating`: 61.63%, `cast_top3_prev_avg_rating`: 30.73%):
  - **LightGBM / XGBoost / CatBoost:** Giữ nguyên `NaN` (native handling) kết hợp 2 cờ `is_debut_director`, `is_debut_cast`.
  - **RandomForest:** Bắt buộc dùng `SimpleImputer(strategy="median")` chỉ `fit` trên `X_train`.

```bash
uv run ruff check src/movierating/modeling tests/
uv run pytest tests/ml_invariants/test_anti_leakage.py tests/ml_invariants/test_behavioral_smoke.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm chia train/val/test theo năm (<=2023 / 2024 / 2025) thay vì K-Fold ngẫu nhiên?"*
   - **Trả lời:** Bài toán thực tế dự đoán phim tương lai từ quá khứ. Chia ngẫu nhiên làm lộ xu hướng thị trường và điểm lịch sử diễn viên tương lai vào tập train; Temporal Split phản ánh đúng hiệu năng triển khai thật.
2. **Hội đồng hỏi:** *"Tại sao nhóm chốt 1 cấu hình 33 features IMDb thay vì làm Ablation nhiều nguồn?"*
   - **Trả lời:** Bộ 33 features trong `imdb_processed` đảm bảo 100% độ phủ đồng nhất trên toàn bộ 54,456 phim (không bị thiên lệch chọn mẫu), hoàn toàn sạch `as-of t₀`; thay cho Ablation đa nguồn, nhóm so sánh chặt 4 họ mô hình và phân tích mức đóng góp từng nhóm đặc trưng (`runtime`, `genres`, `history_features`) qua SHAP.
3. **Hội đồng hỏi:** *"Làm sao chứng minh Optuna tuning không overfit tập Test 2025?"*
   - **Trả lời:** Toàn bộ Optuna trials và lựa chọn mô hình chỉ chạy trên `Val 2024`; tập `Test 2025` bị khóa kín và do TV4 chấm độc lập đúng 1 lần duy nhất sau khi chốt mô hình.
