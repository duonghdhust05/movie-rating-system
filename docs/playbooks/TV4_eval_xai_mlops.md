# Playbook & WBS TV4 — Evaluation, XAI, MLOps & Prospective Tracking (v3.0)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v3.0:** [SRS.md §4.4 & §5](../SRS.md) | **Checklist bàn giao chốt Code Freeze:** [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md) | **Mô tả 45 cột:** [feature_description.md](../feature_description.md)  
> **Nhánh Git:** `feat/tv4-eval-xai-mlops`  
> **Thư mục sở hữu:** [src/movierating/evaluation/](../../src/movierating/evaluation/)  
> **Phạm vi v3.0 (2026-12-09):** Toàn bộ Evaluation, Split Conformal 80%, XAI, MLflow Gate, Error Analysis và KS-test Drift vận hành trên mô hình chính thức của TV3: **`IMDb_Model_Handover/` (`E02_Jina_TabM` & `E01_TabM`)** và bảng chuẩn `data/processed/imdb_processed.parquet` (38 tabular + 2 text).

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **ML Evaluation, XAI & MLOps Engineer** (Giám khảo độc lập & Kỹ sư độ tin cậy AI):
- **Đã hoàn tất:** `metrics.py` (`compute_regression_metrics`, `should_promote_model`, `relative_improvement`, `evaluate_by_slices`) & bản sklearn của `registry.py` (`test_metrics_and_gate.py`, `test_tv4_registry.py` xanh 100%).
- **Nhận từ ai:**
  - Nhận `data/processed/imdb_processed.parquet` (**54,456 × 45**) từ **TV2** và gói `models/IMDb_Model_Handover/` (`E01_TabM.pt`, `E02_Jina_TabM.pt`, `tabular_preprocessing.npz`, `text_preprocessing.npz`, `evaluation_data.npz`, `validation_results.csv`, `inference.py`) từ **TV3**.
  - Nhận `rating_snapshots` cập nhật định kỳ từ **TV1** để chấm Prospective Live Evaluation `2026+`.
- **Bàn giao cho TV5 & Báo cáo cuối:**
  1. `models/IMDb_Model_Handover/conformal_calibration.json` (`{"q_hat": ..., "coverage": 0.80}`) cắm trực tiếp vào `IMDbRatingPredictorAdapter` ([service.py](../../src/movierating/serving/service.py)).
  2. `docs/reports/shap_summary.png` + `docs/reports/model_comparison.csv` (hiển thị trên Tab 2 UI), kèm `test_2025_evaluation.json`, `test_2025_slices.csv`, `top20_errors_test2025.csv`, `drift_report.json`, `prospective_eval_2026.csv`.
  3. Gỡ nốt `1 xfailed` cuối cùng (`test_shap_explain_single_matches_prediction`) để toàn repo đạt **`0 xfailed`**.

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v3.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`W4.1`** | **Metrics, Slice Audit & Model Gate:** `compute_regression_metrics()`, `should_promote_model(min_improvement=0.05)`, `relative_improvement()`, `evaluate_by_slices(votes_col="eval_num_votes")` (TV3 `modeling/train.py` đã import dùng chung). | `FR-EV-01`, `NFR-ML-01`, `NFR-ML-07` | [metrics.py](../../src/movierating/evaluation/metrics.py) | `tests/unit/test_metrics_and_gate.py` xanh 100%. | `Verified` |
| **`W4.2`** | **MLflow Tracking & Registry cho PyTorch Handover:** Giữ `log_model_run()` cũ + bổ sung `log_handover_run()` log gói `IMDb_Model_Handover/` (`mlflow.log_artifacts`), check leakage trên `selected_features.json`, chạy Model Gate `promote_to_production()`. | `FR-EV-02`, `NFR-ML-01`, `NFR-OB-01` | [registry.py](../../src/movierating/evaluation/registry.py) | `test_tv4_registry.py` xanh + unit test mới cho `log_handover_run()`. | `In Progress` |
| **`W4.3`** | **Split Conformal Prediction 80%:** Hiệu chỉnh phần dư `|y_val - y_hat_val|` của `E02_Jina_TabM` trên `Val 2024` ($\alpha = 0.20$), cài `predict_with_interval()` kẹp `[1.0, 10.0]` và xuất `models/IMDb_Model_Handover/conformal_calibration.json`. | `FR-EV-03`, `NFR-ML-04`, `NFR-RL-04` | [conformal.py](../../src/movierating/evaluation/conformal.py) | Unit tests xanh; Empirical Coverage trên `Test 2025` đạt **`[75.0%, 85.0%]`**. | `Next Priority` |
| **`W4.4`** | **XAI Local & Global:** Cài `build_explainer()` + `explain_single(top_k=5)` gỡ `xfail` ở `test_shap_explain_single_matches_prediction`; chạy global attribution (permutation/occlusion trên 35 tabular + `movie_text`) cho `E02_Jina_TabM` trên `Test 2025` xuất `docs/reports/shap_summary.png`. | `FR-EV-04`, `NFR-ML-05`, `NFR-MT-02` | [xai.py](../../src/movierating/evaluation/xai.py), `docs/reports/shap_summary.png` | Toàn repo **`0 xfailed`**; `shap_summary.png` hiển thị được trên Tab 2 UI. | `Next Priority` |
| **`W4.5`** | **Test 2025 Độc lập, Top-20 Error Analysis & KS-Test Drift (10 biến):** Chạy `evaluate_by_slices()`, `export_top_errors(top_n=20)`, và `compute_feature_drift()` (`ks_2samp`) trên **10 biến liên tục**: `runtime_minutes`, `director_prev_movies_count`, `director_prev_avg_rating`, `cast_top3_prev_movies_sum`, `cast_top3_prev_avg_rating`, `director_age`, `writer_age`, `cast_top3_avg_age`, `cast_top3_min_age`, `cast_top3_max_age`. | `FR-EV-05`, `NFR-ML-02`, `NFR-ML-07` | [error_analysis.py](../../src/movierating/evaluation/error_analysis.py), [drift.py](../../src/movierating/evaluation/drift.py) | Xuất `model_comparison.csv`, `test_2025_evaluation.json`, `test_2025_slices.csv`, `top20_errors_test2025.csv`, `drift_report.json` + unit tests. | `Next Priority` |
| **`W4.6`** | **Prospective Live Evaluation (`2026+`):** Cài `evaluate_prospective_predictions(db_conn, min_num_votes=100)` đối chiếu `predictions` với `rating_snapshots`; chạy trên `10–20` phim mới 2026 sau khi TV5 bật API thật & TV1 chạy `snapshot_job.py`. | `FR-EV-05`, `NFR-OB-01` | [prospective.py](../../src/movierating/evaluation/prospective.py) | Unit test khớp tính tay; xuất `docs/reports/prospective_eval_2026.csv`. | `Next Priority` |

---

## 3. Lệnh Kiểm thử (3-Tier Pipeline Gate)

```bash
# Chạy MLflow UI cục bộ
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# Chạy kiểm định của TV4
uv run ruff check src/movierating/evaluation tests/
uv run pytest tests/unit/test_metrics_and_gate.py tests/unit/test_tv4_registry.py tests/ml_invariants/test_behavioral_smoke.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Làm sao chứng minh mô hình Jina + TabM không chỉ khớp quá khứ mà còn đáng tin cậy trên phim mới?"*
   - **Trả lời:** Nhóm có 3 lớp kiểm chứng độc lập: (1) `Test 2025` khóa kín chấm độc lập kèm Slice Audit (`eval_num_votes`, `debut`, `genre_*`), (2) KS-test Data Drift trên 10 biến liên tục giữa Train vs Test/Prospective, và (3) Prospective Live Evaluation lưu dự đoán trước cho phim mới 2026 rồi đối chiếu với `rating_snapshots` thật.
2. **Hội đồng hỏi:** *"Tại sao dùng Split Conformal trên `Val 2024` cho TabM + Jina?"*
   - **Trả lời:** Split Conformal là phương pháp không phụ thuộc họ mô hình (*model-agnostic*), hoạt động trực tiếp trên phần dư `|y_val - y_hat_val|` của mạng neural TabM + Jina mà không cần giả định phân phối chuẩn, xuất file `conformal_calibration.json` để FastAPI trả khoảng 80% có bảo chứng toán học.
3. **Hội đồng hỏi:** *"Với mô hình đa phương thức TabM + Jina (291 chiều), hệ thống giải thích từng dự đoán cho người dùng bằng cách nào?"*
   - **Trả lời:** Ở cấp cục bộ khi serving, `IMDbRatingPredictorAdapter` chạy 1 lần forward batch leave-one-feature-out (occlusion) trên 35 đặc trưng bảng và cả khối text embedding `movie_text` (không chạy lại Jina encoder), trả Top-5 yếu tố cộng/trừ hiển thị trực quan bằng biểu đồ Altair trên Web UI; ở cấp toàn cục, TV4 tổng hợp mức đóng góp từng nhóm đặc trưng vào `shap_summary.png`.
