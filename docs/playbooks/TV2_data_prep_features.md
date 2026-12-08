# Playbook & WBS TV2 — Data Preparation & Feature Engineering (38 Tabular + 2 Text Features)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v3.0:** [SRS.md §4.2 & §5](../SRS.md) | **Từ điển 45 cột:** [feature_description.md](../feature_description.md) | **Bằng chứng ngưỡng `>= 100`:** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)  
> **Nhánh Git:** `feat/tv2-data-prep-features`  
> **Thư mục sở hữu:** [src/movierating/preparation/](../../src/movierating/preparation/)  
> **Phạm vi v3.0 (2026-12-09):** Đồng bộ tuyệt đối (`0` sai lệch trên `54,456 × 40` cột) với Cell 6 của [IMDb_Rating_Jina_TabM.ipynb](../../notebooks/IMDb_Rating_Jina_TabM.ipynb): xuất **38 đặc trưng bảng** (33 lõi + 5 tuổi nhân sự `AGE_COLUMNS`) + **2 cột raw text** (`primary_title`, `movie_text`) + `PeopleHistoryIndex` (kèm `people_meta` O(1)). Các module cũ (v1.0 đa nguồn & bản `cleaners.py` có Budget/FX) đã lưu trữ tại `expired/src/movierating/preparation/`.

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **ML Data & Feature Engineer (Data Quality & Zero-Skew Gatekeeper)**:
- **Nhận từ TV1:** 4 bảng IMDb trong `data/processed/movierating.duckdb` (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots` — 16 trường chuẩn [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md)).
- **Bàn giao cho TV3 & TV4:**
  1. `data/processed/imdb_processed.parquet` (8.22 MB) & `data/processed/imdb_processed.csv` (23.01 MB) — **54,456 dòng × 45 cột** (5 metadata + 38 tabular + 2 raw text).
  2. `data/processed/imdb_feature_schema.json`, [docs/feature_description.md](../feature_description.md), `docs/reports/imdb_data_funnel.json`.
  3. Bộ bằng chứng định lượng ngưỡng `MIN_NUM_VOTES = 100`: [cohort_threshold_report.md](../reports/cohort_threshold_report.md), [cohort_threshold_audit.png](../reports/cohort_threshold_audit.png), `cohort_threshold_audit.{csv,json}`, `cohort_threshold_tradeoff.csv`.
- **Bàn giao cho TV5:** Lớp `FeatureTransformer` (`transform_single_movie()` trả đúng **40 cột** cắm thẳng vào `IMDbRatingPredictorAdapter`, `load_artifacts()`) cùng chỉ mục RAM `models/people_history_index.joblib` (chứa cả lịch sử + `people_meta` để suy luận O(1) không cần truy vấn DB khi cold-start) & `models/people_history_latest.parquet`.

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v3.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Phụ thuộc / Handoff | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`W2.1`** | Làm sạch đặc trưng tĩnh IMDb (đã tỉa gọn `cleaners.py` còn 98 dòng sạch): lọc `runtime_minutes ∈ [30, 360]`, mã hóa multi-hot cố định 26 thể loại `genre_Action..genre_Western` (`IMDB_GENRES`). | `FR-DP-01`, `NFR-RL-03`, `NFR-MT-01` | [cleaners.py](../../src/movierating/preparation/cleaners.py), [transformer.py](../../src/movierating/preparation/transformer.py) | `test_cleaners.py` & `test_dirty_edge_resilience.py` xanh 100%, `0` giá trị `+Inf/-Inf`. | Nhận `movies_raw` từ TV1 | `Verified` |
| **`W2.2`** | Tính 6 lịch sử nhân sự **nghiêm ngặt `as-of t₀`** khớp tuyệt đối Cell 6 TV3: `director` rank-1 (`ORDER BY ordering, nconst`), `cast` top-3 **weighted pooled mean** `sum(prev_sum)/sum(prev_n)`, rating hợp lệ `[1, 10]` & `num_votes >= 100`, debut giữ `NaN`; mở rộng `PeopleHistoryIndex` lưu thêm `people_meta`. | `FR-DP-02`, `NFR-ML-02`, `NFR-PF-01`, `NFR-RL-04` | [history_features.py](../../src/movierating/preparation/history_features.py): `compute_director_history_asof()`, `compute_cast_history_asof()`, `PeopleHistoryIndex` | `test_history_and_cohort.py`, `test_anti_leakage.py`, `PeopleHistoryIndex.lookup < 5 ms` trên 50k credits. | Dùng trong `W2.5` & TV5 | `Verified` |
| **`W2.3`** | Lọc cohort (`num_votes >= 100`, `averageRating ∈ [1, 10]`), chia **Temporal Split** rời rạc (`train <= 2023`, `val == 2024`, `test == 2025`, `prospective >= 2026`), khóa cứng `FORBIDDEN_LEAKAGE_COLUMNS`, hỗ trợ `extract_feature_matrix(df, include_text=False\|True)`. | `FR-DP-03`, `NFR-ML-02`, `NFR-ML-03` | [cohort.py](../../src/movierating/preparation/cohort.py): `filter_valid_cohort()`, `assign_temporal_split()`, `extract_feature_matrix()` | `test_feature_table_contract.py` xanh 100%; `54,456` phim (`42,654` / `5,056` / `4,278` / `2,468`), `0` trùng `tconst`, `0` cột cấm. | Khóa ranh giới TV2 → TV3/TV4 | `Verified` |
| **`W2.4`** | **Cohort Threshold & Label Stability Audit (`MIN_NUM_VOTES = 100`):** Kiểm định 126,036 phim theo 8 khoảng `numVotes`, phân tích đánh đổi Temporal Coverage & History Pollution. | `FR-DP-04`, `NFR-ML-03` | [cohort_threshold_report.md](../reports/cohort_threshold_report.md), [cohort_threshold_audit.png](../reports/cohort_threshold_audit.png), `cohort_threshold_audit.{csv,json}`, `cohort_threshold_tradeoff.csv` | Chứng minh điểm gãy `-0.608` tại mốc `100`, chặn `68.5%` lịch sử đạo diễn `>= 8.5` ảo. | Bàn giao TV3, TV4, TV5 (Tab 2 UI) | `Verified` |
| **`W2.5`** | Đồng bộ `FeatureTransformer` xuất **45 cột batch / 40 cột serving** (38 tabular gồm 5 `AGE_COLUMNS` `[0, 110]` + `primary_title` + `movie_text` đúng mẫu Cell 6, không chạy embedding/scaling trong TV2), viết [feature_description.md](../feature_description.md) & CLI rebuild. | `FR-DP-05`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-02`, `NFR-RL-04` | [transformer.py](../../src/movierating/preparation/transformer.py), [feature_description.md](../feature_description.md) | Rebuild CLI `48 s` (`54,456 × 45`); `test_ac01_notebook_cell6_sql_exact_parity` + đối chiếu 54,456 dòng thực với SQL Cell 6 → **`0` sai lệch** (`atol=1e-12` + exact string). | Bàn giao TV3, TV4, TV5 | `Verified` |

---

## 3. Lệnh vận hành & Kiểm thử (3-Tier Pipeline Gate)

```bash
# Rebuild toàn bộ imdb_processed.{parquet,csv}, schema & models/people_history_*
uv run python -m movierating.preparation.transformer --db-url duckdb:///data/processed/movierating.duckdb

# Chạy toàn bộ 3 tầng kiểm định của TV2
uv run ruff check src/movierating/preparation tests/
uv run pytest tests/unit/test_cleaners.py tests/unit/test_history_and_cohort.py tests/contracts/test_feature_table_contract.py tests/ml_invariants/ -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao TV2 cắt cohort tại `numVotes >= 100` mà không phải `50` hay `500`?"*
   - **Trả lời:** TV2 đã kiểm định định lượng trên đủ 126,036 phim ([cohort_threshold_report.md](../reports/cohort_threshold_report.md)): ngay tại ranh giới `99 → 100` votes, `mean` rơi đột ngột `-0.608` điểm (`6.238 → 5.630`) và tỉ lệ điểm `>= 8.5` giảm gần 3 lần (`6.02% → 2.15%`). Chọn `500` làm mất `54%` tập `Test 2025`; không lọc `>= 100` trong `history_features` làm `68.5%` lịch sử đạo diễn `>= 8.5` bị thổi phồng ảo.
2. **Hội đồng hỏi:** *"TV2 xử lý các trường kiểu chuỗi (`primaryTitle`, `originalTitle`, `primaryName`, `primaryProfession`) như thế nào để tránh lặp việc với TV3?"*
   - **Trả lời:** TV2 không bỏ các trường string và cũng không chạy Jina embedding ở tầng Data Preparation (giữ TV2 thuần CPU, latency serving `< 5 ms`). TV2 trích xuất `birthYear` thành 5 đặc trưng tuổi `[0, 110]` và định dạng các trường chuỗi thành `primary_title` & `movie_text` theo đúng template Cell 6 để cắm thẳng vào `IMDbRatingPredictor` của TV3.
3. **Hội đồng hỏi:** *"Làm sao chứng minh không có Train-Serving Skew giữa notebook huấn luyện của TV3 và `src/` của TV2?"*
   - **Trả lời:** Ngoài kiểm thử `test_ac01_notebook_cell6_sql_exact_parity`, TV2 đã đối chiếu trực tiếp toàn bộ **54,456 dòng × 40 cột** (`38 tabular + 2 text`) của `imdb_processed.parquet` với SQL Cell 6 gốc của notebook TV3 → **0 sai lệch** (`atol=1e-12` và exact string match), đồng thời `transform_single_movie()` từ `fetch_movie_ondemand()` khớp 100% với dòng batch tương ứng.
