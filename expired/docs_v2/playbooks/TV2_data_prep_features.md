# Playbook & WBS TV2 — Data Preparation & Feature Engineering (33 IMDb Features)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v2.0:** [SRS.md §4.2 & §5](../SRS.md) | **Từ điển 33 Features:** [feature_description.md](../feature_description.md) | **Bằng chứng ngưỡng `>= 100`:** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)  
> **Nhánh Git:** `feat/tv2-data-prep-features`  
> **Thư mục sở hữu:** [src/movierating/preparation/](../../src/movierating/preparation/)  
> **Phạm vi v2.0 (2026-12-08):** Bàn giao duy nhất bộ **33 features IMDb sạch (`imdb_processed.parquet` / `.csv`)** + `PeopleHistoryIndex` + bộ kiểm định ngưỡng `MIN_NUM_VOTES = 100`. Các module đa nguồn cũ (`matching.py`, `text_features.py`, `akas_features.py`, `wikidata_extended_features.py`) và bảng 92 cột đã lưu trữ tại `expired/`.

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **ML Data & Feature Engineer (Data Quality & Anti-Leakage Gatekeeper)**:
- **Nhận từ TV1:** 4 bảng IMDb trong `data/processed/movierating.duckdb` (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots` — 16 trường chuẩn [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md)).
- **Bàn giao cho TV3 & TV4:**
  1. `data/processed/imdb_processed.parquet` (1.10 MB) & `data/processed/imdb_processed.csv` (5.85 MB) — **54,456 dòng × 38 cột** (5 metadata + 33 features sạch).
  2. `data/processed/imdb_feature_schema.json`, [docs/feature_description.md](../feature_description.md), `docs/reports/imdb_data_funnel.json`.
  3. Bộ bằng chứng định lượng ngưỡng `MIN_NUM_VOTES = 100`: [cohort_threshold_report.md](../reports/cohort_threshold_report.md), [cohort_threshold_audit.png](../reports/cohort_threshold_audit.png), `cohort_threshold_audit.{csv,json}`, `cohort_threshold_tradeoff.csv`.
- **Bàn giao cho TV5:** Lớp `FeatureTransformer` (`transform_single_movie()`, `load_artifacts()`) cùng chỉ mục RAM `models/people_history_index.joblib` & `models/people_history_latest.parquet` để suy luận 1 phim trong `< 60 ms` và `0` train-serving skew.

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v2.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Phụ thuộc / Handoff | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`W2.1`** | Làm sạch đặc trưng tĩnh IMDb: lọc `runtime_minutes ∈ [30, 360]` (ngoài biên/bẩn → `NaN`), mã hóa multi-hot cố định 26 thể loại `genre_Action..genre_Western` (`IMDB_GENRES`). | `FR-DP-01`, `NFR-RL-03`, `NFR-MT-01` | [cleaners.py](../../src/movierating/preparation/cleaners.py), [transformer.py](../../src/movierating/preparation/transformer.py): `_vectorized_clean_runtime()`, `_encode_genre_matrix()` | `test_cleaners.py` & `test_dirty_edge_resilience.py` xanh 100%, `0` giá trị `+Inf/-Inf`. | Nhận `movies_raw` từ TV1 | `Verified` |
| **`W2.2`** | Tính 6 đặc trưng lịch sử nhân sự **nghiêm ngặt `as-of t₀`** (`prev_start_year < current_start_year`, `num_votes >= 100`): 3 cột đạo diễn + 3 cột top-3 diễn viên; giữ `NaN` (không `fillna(0)`) cho nghệ sĩ debut; xây dựng `PeopleHistoryIndex` tra cứu RAM `O(1)`. | `FR-DP-02`, `NFR-ML-02`, `NFR-PF-01`, `NFR-RL-04` | [history_features.py](../../src/movierating/preparation/history_features.py): `compute_director_history_asof()`, `compute_cast_history_asof()`, `PeopleHistoryIndex` | `test_history_and_cohort.py`, `test_anti_leakage.py` (biến đổi 2025 → `Δ = 0.0`), `PeopleHistoryIndex.lookup < 5 ms` trên 50k credits. | Dùng trong `W2.5` & TV5 | `Verified` |
| **`W2.3`** | Lọc cohort (`num_votes >= 100`, `averageRating ∈ [1.0, 10.0]`), chia **Temporal Split** rời rạc (`train <= 2023`, `val == 2024`, `test == 2025`, `prospective >= 2026`), đổi tên `average_rating -> target_rating`, `num_votes -> eval_num_votes`, khóa cứng `FORBIDDEN_LEAKAGE_COLUMNS`. | `FR-DP-03`, `NFR-ML-02`, `NFR-ML-03` | [cohort.py](../../src/movierating/preparation/cohort.py): `filter_valid_cohort()`, `assign_temporal_split()`, `extract_feature_matrix()`, `assert_no_forbidden_columns()` | `test_feature_table_contract.py` xanh 100%; `54,456` phim (`42,654` / `5,056` / `4,278` / `2,468`), `0` trùng `tconst`, `0` cột cấm trong `X`. | Khóa ranh giới TV2 → TV3/TV4 | `Verified` |
| **`W2.4`** | **Cohort Threshold & Label Stability Audit (`MIN_NUM_VOTES = 100`):** Kiểm định 126,036 phim theo 8 khoảng `numVotes`, phân tích đánh đổi Temporal Coverage (`T ∈ {1..1000}`) và kiểm tra History Pollution (`min_num_votes=1` vs `100`). | `FR-DP-04`, `NFR-ML-03` | [cohort_threshold_report.md](../reports/cohort_threshold_report.md), [cohort_threshold_audit.png](../reports/cohort_threshold_audit.png), `cohort_threshold_audit.{csv,json}`, `cohort_threshold_tradeoff.csv` | Chứng minh điểm gãy `-0.608` tại mốc `100`, tỉ lệ cực đoan giảm `3.4×`, chặn `68.5%` lịch sử đạo diễn `>= 8.5` ảo. | Bàn giao TV3, TV4, TV5 (Tab 2 UI) | `Verified` |
| **`W2.5`** | Đóng gói `FeatureTransformer` 1-config 33 cột dùng chung Batch & Single Serving (`fit_transform_batch`, `transform_single_movie`, `save_artifacts`, `load_artifacts`), viết từ điển [feature_description.md](../feature_description.md) và CLI rebuild. | `FR-DP-05`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-02`, `NFR-RL-04` | [transformer.py](../../src/movierating/preparation/transformer.py), [feature_description.md](../feature_description.md) | Rebuild CLI `< 30 s` (`54,456 × 33`); `test_train_serving_skew.py` (`atol=1e-12`), `test_determinism_idempotency.py`, `test_behavioral_smoke.py` xanh 100%. | Bàn giao TV3, TV4, TV5 | `Verified` |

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

1. **Hội đồng hỏi:** *"Tại sao TV2 cắt cohort tại `numVotes >= 100` (loại 56.8% phim) mà không phải `50` hay `500`?"*
   - **Trả lời:** TV2 đã chạy kiểm định định lượng trên đủ 126,036 phim ([cohort_threshold_report.md](../reports/cohort_threshold_report.md)): ngay tại ranh giới `99 → 100` votes, `mean` rơi đột ngột `-0.608` điểm (`6.238 → 5.630`) và tỉ lệ điểm `>= 8.5` giảm gần 3 lần (`6.02% → 2.15%`). Chọn `50` kéo cụm nhiễu `50–99` vào nhãn; chọn `500` làm mất `54%` tập `Test 2025`. Ngoài ra, không lọc `>= 100` trong `history_features` làm `68.5%` trường hợp đạo diễn `>= 8.5` bị thổi phồng ảo.
2. **Hội đồng hỏi:** *"Tại sao từ 16 cột IMDb ban đầu sau `preparation` lại còn 5 cột metadata + 33 cột feature?"*
   - **Trả lời:** Dữ liệu gốc ở dạng 1-N (mỗi phim lặp 10–15 dòng theo nhân sự). TV2 loại cột hằng số (`titleType`, `isAdult`) và text định danh (`primaryTitle`, `nconst`), tách `genres` thành 26 cột multi-hot `0/1`, nén bảng nhân sự thành 6 cột lịch sử `as-of t₀`, cộng với `runtime_minutes` sạch thành đúng 33 đặc trưng số.
3. **Hội đồng hỏi:** *"Làm sao bảo đảm không có Data Leakage và không bị lệch Train-Serving Skew?"*
   - **Trả lời:** Toàn bộ lịch sử nhân sự chỉ xét phim `prev_start_year < current_start_year` (kiểm chứng bằng phép thử đảo nhãn 2025 → `Δ = 0.0`); `extract_feature_matrix()` khóa cứng `FORBIDDEN_LEAKAGE_COLUMNS`; cả batch train và single inference đều dùng chung 1 lớp `FeatureTransformer` với độ lệch `max |ΔX| < 1e-12`.
