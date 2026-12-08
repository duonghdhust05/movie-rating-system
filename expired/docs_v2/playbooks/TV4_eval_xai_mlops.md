# Playbook & WBS TV4 — Evaluation, XAI, MLOps & Prospective Tracking

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v2.0:** [SRS.md §4.4 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md) | **Audit ngưỡng `>= 100` (TV2):** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)  
> **Nhánh Git:** `feat/tv4-eval-xai-mlops`  
> **Thư mục sở hữu:** [src/movierating/evaluation/](../../src/movierating/evaluation/)  
> **Phạm vi v2.0 (2026-12-08):** Toàn bộ Evaluation, Conformal 80%, SHAP, MLflow Gate, Error Analysis và Drift chạy trên **1 cấu hình duy nhất: 33 features IMDb sạch (`imdb_processed.parquet`)**.

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **ML Evaluation, XAI & MLOps Engineer** (Giám khảo độc lập & Kỹ sư độ tin cậy AI — **không phải** Software QA viết test hộ nhóm):
- **Ưu tiên số 1 ngay bây giờ (Unblock TV3):** Mở PR đầu tiên hoàn thiện **`metrics.py`** (đổi default `votes_col="eval_num_votes"`) + **`registry.py`** (MLflow Tracking & Model Gate) để TV3 import dùng chung.
- **Nhận từ ai:**
  - Nhận `imdb_processed.parquet` (33 features) từ **TV2** và model artifacts (`Train`-fitted + `models/best_model.joblib`) + MLflow runs từ **TV3**.
  - Nhận `rating_snapshots` cập nhật định kỳ từ **TV1** (Wave 3) để chấm Prospective Live Evaluation.
- **Bàn giao cho TV5:** Model alias **`production`** trên MLflow Registry + **`predict_with_interval()`** (Conformal 80%) + **`explain_single()`** (Top-5 SHAP trên 33 cột) + `docs/reports/shap_summary.png`.

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v2.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Phụ thuộc / Handoff | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`W4.1`** | *(Priority 1 — Unblock TV3)* **Metrics, Slice Audit & Model Gate:** Cài `compute_regression_metrics()` (`mae`, `rmse`, `r2`, `within_0_5_pct`, `within_1_0_pct`), `should_promote_model(val_mae, baseline_mae, min_improvement=0.05)`, và `evaluate_by_slices()` trên đúng các lát cắt của 33 features (`genre_*`, `is_debut_director`, `is_debut_cast`, `eval_num_votes` `100–999` vs `>= 1000`, `release_year`; đổi mặc định `votes_col="eval_num_votes"`). | `FR-EV-01`, `NFR-ML-01`, `NFR-ML-07`, `NFR-MT-01`, `NFR-MT-02` | [metrics.py](../../src/movierating/evaluation/metrics.py) | Gỡ `@pytest.mark.xfail` ở `tests/unit/test_metrics_and_gate.py` xanh 100%; thêm unit tests cho `evaluate_by_slices()`. | Mở khóa TV3 (`W3.3`) | `Next Priority` |
| **`W4.2`** | *(Priority 1 — Unblock TV3)* **MLflow Tracking & Model Registry:** Cài `setup_mlflow()`, `log_model_run()`, và `promote_to_production()` thực thi Model Promotion Gate (chỉ gắn alias `production` khi vượt baseline `>= 5%` và sạch leakage). | `FR-EV-02`, `NFR-ML-01`, `NFR-OB-01` | [registry.py](../../src/movierating/evaluation/registry.py) | Unit tests kiểm chứng từ chối promote khi `< 5%` và chấp nhận khi `>= 5%`; TV5 load được model alias `production`. | Mở khóa TV3 (`W3.3`) & TV5 (`W5.2`) | `Next Priority` |
| **`W4.3`** | **Conformal Prediction 80% (`MAPIE`):** Cài `fit_conformal_regressor()` hiệu chỉnh trên `Val 2024` (dùng model fit trên `Train <= 2023`, `alpha = 0.20`), và `predict_with_interval(conformal_model, X_single)` trả `(y_hat, ci_lower, ci_upper)` kẹp trong `[1.0, 10.0]`. | `FR-EV-03`, `NFR-ML-04`, `NFR-RL-04` | [conformal.py](../../src/movierating/evaluation/conformal.py) | Unit tests xác nhận `1.0 <= ci_lower <= y_hat <= ci_upper <= 10.0`; Empirical Coverage trên `Test 2025` đạt `[75.0%, 85.0%]`. | Cần `W3.4` (TV3) → bàn giao TV5 | `Planned` |
| **`W4.4`** | **SHAP Explainability (Local & Global):** Cài `build_explainer()` (`shap.TreeExplainer`) và `explain_single(explainer, X_single_row, top_k=5)` trả Top-5 dict khớp `ShapFactor` giảm dần theo `|shap_impact|`; xuất biểu đồ toàn cục `docs/reports/shap_summary.png` trên `Test 2025` (chứng minh đóng góp của `runtime_minutes`, `genres`, `history_features`). | `FR-EV-04`, `NFR-ML-05`, `NFR-MT-02` | [xai.py](../../src/movierating/evaluation/xai.py), `docs/reports/shap_summary.png` | Gỡ `xfail` ở `test_shap_explain_single_matches_prediction` xanh 100% (`additivity err <= 1e-3`); `shap_summary.png` hiển thị được trên Tab 2 UI. | Cần `W3.4` (TV3) → bàn giao TV5 | `Planned` |
| **`W4.5`** | **Test 2025 Độc lập, Top-20 Error Analysis & Data Drift:** Chấm điểm khóa `Test 2025` đúng **1 lần duy nhất** (tổng thể + Slice Audit `NFR-ML-07`), xuất `top20_errors_test2025.csv` kèm phân loại nguyên nhân (đạo diễn/diễn viên debut, review-bomb, phim ít vote `100–250`, thể loại phương sai lớn), và chạy KS-test Drift (`ks_2samp`) trên **5 biến liên tục thực có**: `runtime_minutes`, `director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `director_prev_movies_count`, `cast_top3_prev_movies_sum`. | `FR-EV-05`, `NFR-ML-02`, `NFR-ML-07`, `NFR-OB-01` | [error_analysis.py](../../src/movierating/evaluation/error_analysis.py), [drift.py](../../src/movierating/evaluation/drift.py) | Xuất `docs/reports/test_2025_evaluation.json`, `top20_errors_test2025.csv`, `drift_report.json` + unit tests xanh. | Hoàn tất Gate 2B (0 `xfail` toàn repo) | `Planned` |
| **`W4.6`** | **Prospective Live Evaluation (`2026+`):** Chọn `10–20` phim mới cuối 2026 (`t₀ = 0` và `T-7`), gọi API TV5 ghi vào bảng `predictions`; sau 1–3 tuần (khi TV1 chạy `snapshot_job.py` và phim đạt `>= 100` votes), chạy `evaluate_prospective_predictions()` xuất `docs/reports/prospective_eval_2026.csv`. | `FR-EV-05`, `NFR-OB-01` | [prospective.py](../../src/movierating/evaluation/prospective.py) | Unit test khớp tính tay; xuất bảng *Predicted vs. Actual* + *Live Coverage* cho báo cáo cuối. | Phối hợp TV1 (`W1.5`) & TV5 (`W5.2`) | `Planned (Wave 3)` |

---

## 3. Lệnh Kiểm thử (3-Tier Pipeline Gate)

```bash
# Chạy MLflow UI cục bộ
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# Chạy kiểm định của TV4
uv run ruff check src/movierating/evaluation tests/
uv run pytest tests/unit/test_metrics_and_gate.py tests/ml_invariants/test_behavioral_smoke.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Làm sao biết mô hình hoạt động thật trên phim mới chứ không chỉ khớp quá khứ?"*
   - **Trả lời:** Nhóm có 2 lớp kiểm chứng: (1) tập khóa `Test 2025` chỉ chấm đúng 1 lần duy nhất sau khi đóng băng mô hình, và (2) **Prospective Live Evaluation** đóng băng dự đoán cho 10–20 phim mới cuối 2026 kèm timestamp trước khi đủ vote, rồi đối chiếu điểm thật từ `rating_snapshots`.
2. **Hội đồng hỏi:** *"Tại sao cần Conformal Prediction trả khoảng `[lower, upper]` thay vì 1 con số?"*
   - **Trả lời:** Chất lượng phim có độ bất định tự nhiên (đặc biệt với đạo diễn/diễn viên mới chưa có lịch sử phim trước đó). Conformal hiệu chỉnh phần dư trên `Val 2024` cung cấp khoảng tin cậy có bảo chứng bao phủ 80%.
3. **Hội đồng hỏi:** *"Giải thích cho người dùng bằng cách nào khi mô hình đoán một phim chỉ đạt 5.9 điểm?"*
   - **Trả lời:** Dùng `TreeExplainer` của SHAP tách đóng góp cộng/trừ của Top-5 yếu tố trong 33 đặc trưng (`director_prev_avg_rating`, `cast_top3_prev_avg_rating`, `runtime_minutes`, `genre_*`) hiển thị trực tiếp bằng biểu đồ thanh ngang trên Web UI.
