# Playbook & WBS TV3 — EDA & Multimodal Modeling (Frozen Jina v5 Nano × TabM)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v3.0:** [SRS.md §4.3 & §5](../SRS.md) | **Checklist TV4/TV5:** [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md) | **Mô tả 38 Tabular + 2 Text Features:** [feature_description.md](../feature_description.md) | **Notebook thực nghiệm chuẩn:** [IMDb_Rating_Jina_TabM.ipynb](../../notebooks/IMDb_Rating_Jina_TabM.ipynb)  
> **Nhánh Git:** `feat/tv3-eda-modeling`  
> **Thư mục sở hữu:** [src/movierating/modeling/](../../src/movierating/modeling/)  
> **Kiến trúc chốt (2026-12-09):** 2 thực nghiệm đối chứng công bằng trên cùng bộ `data/processed/imdb_processed.parquet` (38 tabular features + 2 raw text columns từ 4 file IMDb `.tsv.gz` chính thức, không dùng plot/review/API trả phí):
> - **`E01_TabM`:** 35 đặc trưng bảng (32 cột sau EDA + 3 missing indicators) → **TabM (ICLR 2025)**.
> - **`E02_Jina_TabM` *(Recommended)*:** 35 đặc trưng bảng + 256 chiều text embedding từ frozen **`jinaai/jina-embeddings-v5-text-nano-text-matching`** (`291` chiều) → **TabM** (`< 1M` tham số trainable, ngân sách 4 GiB RAM / 4 GiB VRAM, không fine-tune encoder, không Optuna tuning hàng loạt).
> - *(Các module kế hoạch cũ `ablation.py`, `tune.py`, `baselines_v2_stub.py`, `train_v2_stub.py` đã lưu trữ tại `expired/src/movierating/modeling/`.)*

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **Data Scientist / ML Modeler**:
- **Nhận từ TV2:** `data/processed/imdb_processed.parquet` & `.csv` (**45 cột**: 5 metadata + 38 tabular features + `primary_title` + `movie_text`) đã đồng bộ tuyệt đối (`atol=1e-12`) với Cell 6 của notebook, kèm [feature_description.md](../feature_description.md).
- **Nhận từ TV4:** `compute_regression_metrics()` trong [metrics.py](../../src/movierating/evaluation/metrics.py) (Single Source of Truth cho MAE, RMSE, R², Accuracy@0.5, Accuracy@1.0) và [registry.py](../../src/movierating/evaluation/registry.py).
- **Bàn giao cho TV4 & TV5 (`IMDb_Model_Handover/`):**
  1. Biểu đồ & bảng EDA (`docs/reports/eda_*.png`, CSV) cho Tab 2 Streamlit (`ui/app.py`).
  2. Gói model bàn giao chuẩn gồm: `E01_TabM.pt`, `E02_Jina_TabM.pt`, `tabular_preprocessing.npz`, `text_preprocessing.npz`, `embedding_config.json`, `selected_features.json`, `validation_results.csv`, `inference.py` (`IMDbRatingPredictor`) — cắm trực tiếp vào `IMDbRatingPredictorAdapter` trong [service.py](../../src/movierating/serving/service.py).
- **Ràng buộc bắt buộc:**
  - **Không rò rỉ dữ liệu:** Toàn bộ EDA, lọc 6 cột (`DROP_REASONS`), `TabularPreprocessor` (median + z-score) và `TextEmbeddingScaler` (z-score) **chỉ `fit` trên `train` (`<= 2023`)**; lựa chọn checkpoint theo early stopping **chỉ trên `Val 2024`**; khóa chặt `Test 2025`.
  - **Ngân sách & tái lập:** Pin `SEED = 42`, `< 1,000,000` tham số trainable, không fit lại preprocessing trên `val`/`test`/`serving`.

---

## 2. Cấu trúc Module & WBS Chi tiết (`src/movierating/modeling/`)

| Mã WBS | Gói công việc & Nội dung thực thi | Module chuẩn | Tiêu chí Nghiệm thu (DoD) | Kết quả thực nghiệm (Test 2025) |
| :--- | :--- | :--- | :--- | :--- |
| **`W3.1`** | **EDA chỉ trên `train` (Cells 9–18):** Phân bố target, thống kê theo năm, chất lượng & tỉ lệ thiếu từng đặc trưng, thống kê theo 26 thể loại, tương quan Spearman (`>= 0.85`), Mutual Information, và độ phủ 6 trường trong `movie_text`. | [eda.py](../../src/movierating/modeling/eda.py) (`generate_eda_reports`) | Xuất đủ `eda_*.png` + CSV chỉ từ `split == 'train'`; Tab 2 UI tự động nạp biểu đồ. | Đã hoàn tất |
| **`W3.2`** | **Feature Selection & Tabular Preprocessing (Cells 20–24):** Loại 6 cột EDA (`genre_Film_Noir`, `genre_Short`, `genre_Game_Show`, `genre_Talk_Show`, `writer_age`, `cast_top3_max_age`: `38 → 32`), thêm 3 cờ thiếu (`is_runtime_missing`, `is_director_age_missing`, `is_cast_age_missing`: `32 → 35`), median imputation + z-score (giữ binary `genre_*`/`is_*` ở `{0,1}`). | [preprocessing.py](../../src/movierating/modeling/preprocessing.py) (`TabularPreprocessor`) | Round-trip `tabular_preprocessing.npz` khớp `atol=1e-12`; không `NaN`/`Inf`; không rò rỉ `val`/`test`. | `35` tabular features |
| **`W3.3`** | **Frozen Jina v5 Nano Embedding & Fusion (Cells 25–37):** Chunked memmap encoding (`dim=256`, `max_length=192`, L2-norm) có cache SHA-256 trên `(tconst, movie_text)`, `TextEmbeddingScaler` fit trên `train`, ghép `[X_tab(35), X_text(256)] → X_fusion(291)`. | [embeddings.py](../../src/movierating/modeling/embeddings.py) (`encode_movie_texts`, `TextEmbeddingScaler`, `fuse_tabular_and_text`) | Cache hit 100% khi lặp lại; L2 norm ≈ `1.0`; ma trận fusion `291` chiều hữu hạn 100%. | `291` fused dims |
| **`W3.4`** | **Temporal Split, Baselines & Huấn luyện TabM (Cells 39–46):** `split_by_year()`, 2 baseline gọn (`ConstantMedianBaseline`, `GenreMeanBaseline`), huấn luyện `E01_TabM` & `E02_Jina_TabM` (`n_blocks=3, d_block=256, k=8, dropout=0.1`, Huber loss `delta=1.0`, `target_offset=mean(y_train)`, AdamW, early stopping Val MAE, clamp `[1,10]`). | [baselines.py](../../src/movierating/modeling/baselines.py), [train.py](../../src/movierating/modeling/train.py) (`split_by_year`, `train_tabm`, `run_experiments`) | `test_temporal_split_strictly_ordered` & `test_tabm_beats_median_baseline_and_roundtrips_checkpoint` **PASS**; dùng chung `compute_regression_metrics()` (TV4). | **E01 TabM:** MAE `0.80016`, RMSE `1.08476`, R² `0.40513`<br>**E02 Jina+TabM:** MAE **`0.78583`**, RMSE **`1.06401`**, R² **`0.42766`** |
| **`W3.5`** | **Inference chuẩn & Đóng gói Handover (Cells 56–58):** Class `IMDbRatingPredictor` và `export_handover_package()` xuất đủ checkpoint + `.npz` + `embedding_config.json` + `inference.py` cắm trực tiếp vào FastAPI (`IMDbRatingPredictorAdapter`). | [inference.py](../../src/movierating/modeling/inference.py), [service.py](../../src/movierating/serving/service.py) | Round-trip `IMDbRatingPredictor.predict()` khớp `IMDbRatingPredictorAdapter` `atol=1e-5` và trả Top-5 local occlusion factors. | Recommended: **`E02_Jina_TabM`** |

---

## 3. Lệnh Chạy & Kiểm thử

```bash
# Cài TabM cho training/inference cục bộ
uv pip install tabm==0.0.3

# Chạy huấn luyện đầy đủ từ imdb_processed.parquet
uv run python -m movierating.modeling.train --feature-path data/processed/imdb_processed.parquet --output-dir models/tv3_artifacts

# Kiểm thử chất lượng mã nguồn & 3 tầng pytest
uv run ruff check src/movierating/modeling/ tests/
uv run pytest tests/unit/test_modeling_tv3.py tests/ml_invariants/test_anti_leakage.py tests/ml_invariants/test_behavioral_smoke.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm dùng Frozen Jina v5 Nano + TabM thay vì chỉ dùng GBDT trên 33 cột bảng?"*
   - **Trả lời:** Các trường chuỗi (`primaryTitle`, `originalTitle`, `genres`, tên & nghề nghiệp của đạo diễn/biên kịch/top-3 diễn viên) chứa tín hiệu ngữ nghĩa và thương hiệu nhân sự rất giàu thông tin mà đặc trưng bảng thuần bỏ sót. Đóng băng Jina v5 Nano (0 tham số trainable) kết hợp TabM (`< 1M` tham số) giúp giữ ngân sách `<= 4 GiB` RAM/VRAM và cải thiện trực tiếp trên `Test 2025` (MAE giảm từ `0.80016` xuống `0.78583`, R² tăng từ `0.40513` lên `0.42766`).
2. **Hội đồng hỏi:** *"Làm sao bảo đảm không có Train-Serving Skew giữa notebook huấn luyện và backend FastAPI?"*
   - **Trả lời:** Pipeline TV2 (`FeatureTransformer`) đã được đối chiếu bit-for-bit (`0` sai lệch trên toàn bộ 54,456 phim × 40 cột, `atol=1e-12`) với SQL Cell 6 của notebook, và backend phục vụ trực tiếp bằng `IMDbRatingPredictorAdapter` nạp đúng `tabular_preprocessing.npz`, `text_preprocessing.npz` và checkpoint `E02_Jina_TabM.pt` đã xuất (không fit lại preprocessing khi inference).
3. **Hội đồng hỏi:** *"Tại sao giữ 3 missing indicators nhưng không thêm indicator cho `director_prev_avg_rating` và `cast_top3_prev_avg_rating`?"*
   - **Trả lời:** EDA trên tập train kiểm chứng `director_prev_avg_rating.isna()` trùng 100% với `is_debut_director == 1` và `cast_top3_prev_avg_rating.isna()` trùng 100% với `is_debut_cast == 1`; do đó chỉ cần thêm 3 cờ thiếu cho `runtime_minutes`, `director_age` và `cast_top3_avg_age` để tránh đa cộng tuyến.
