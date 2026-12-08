# Playbook TV2 — Data Preparation & Feature Engineering

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả yêu cầu:** [SRS.md §4.2 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md) | **Audit ngưỡng `>= 100`:** [cohort_threshold_report.md](../reports/cohort_threshold_report.md)
> **Nhánh Git gợi ý:** `feat/tv2-data-prep-features`
> **Thư mục sở hữu:** [src/movierating/preparation/](../../src/movierating/preparation/)
>
> **Cập nhật phạm vi chính thức (2026-12-08 — Kế hoạch 1-Config IMDb 33 Features):**
> TV2 bàn giao duy nhất bộ **`data/processed/imdb_processed.parquet` / `.csv`** (54,456 dòng × 38 cột = 5 metadata + 33 features IMDb sạch) kèm `imdb_feature_schema.json`, `models/people_history_*`, và báo cáo chứng minh ngưỡng `MIN_NUM_VOTES = 100` ([cohort_threshold_report.md](../reports/cohort_threshold_report.md)). Các module đa nguồn cũ (`matching.py`, `text_features.py`, `akas_features.py`, `wikidata_extended_features.py`) và artifact 92 cột đã được lưu trữ tại `expired/`.

---

## 1. High-Level — Vai trò & Tầm quan trọng của bạn

Bạn là **người gác cổng chất lượng dữ liệu (Data Quality & Anti-Leakage Gatekeeper)**. Trong Machine Learning có câu *"Garbage In, Garbage Out"* — mô hình của TV3 có tốt đến mấy cũng vô nghĩa nếu dữ liệu đầu vào bị sai đơn vị tiền tệ, ghép nhầm phim trùng tên, hoặc dính thông tin tương lai.

- **Bạn nhận từ ai:** Nhận 5 bảng raw (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `wiki_revisions`) và `data/sample/sample_1000.parquet` từ **TV1**.
- **Bạn giao cho ai:**
  1. Giao file **`data/processed/feature_table.parquet`** (đã chia sẵn `train / val / test`) + báo cáo **Data Funnel** cho **TV3** và **TV4**.
  2. Giao class **`FeatureTransformer`** (hàm biến đổi 1 bộ phim thô thành vector số `X`) cho **TV5** dùng trong API `POST /predict` khi người dùng nhập phim mới.
- **Nếu bạn làm sai, dự án gãy ở đâu?**
  - Nếu bạn giữ nhầm cột `num_votes` hoặc tính điểm trung bình của đạo diễn bằng *cả phim tương lai năm 2025* cho phim năm 2018: điểm MAE sẽ đẹp giả tạo khi test nội bộ, nhưng ra đời thật với phim mới sẽ đoán sai hoàn toàn.
  - Nếu bạn viết logic biến đổi dữ liệu rời rạc chỉ chạy cho batch (không đóng gói thành `FeatureTransformer`): TV5 không thể nối vào API dự đoán live.

---

## 2. Kiến thức chuyên môn cốt lõi (Zero-to-One)

1. **Entity Resolution (Ghép nối thực thể 2 tầng):**
   - Trong thế giới phim ảnh, rất nhiều phim trùng tên (ví dụ có nhiều phim tên *Dune* hay *Cinderella* ở các năm khác nhau). Nếu chỉ ghép theo tên phim, dữ liệu rất dễ bị nối nhầm và chạy chậm.
   - Cách chuẩn của TV2 là **2 tầng**:
     - *Tầng 1 (Khớp theo ID):* Ghép thẳng `tconst` của IMDb với thuộc tính `P345` từ Wikidata. Tầng này chính xác gần như 100%.
     - *Tầng 2 (Fallback Fuzzy):* Với số ít bản ghi chưa có ID, chuẩn hóa tên (chữ thường, bỏ dấu câu, bỏ chữ "The/A") + kiểm tra `release_year` lệch tối đa $\pm 1$ năm, rồi tính độ giống chuỗi bằng thư viện `rapidfuzz` (chỉ nhận khi điểm `>= 92/100`).
2. **Data Funnel (Biểu đồ phễu dữ liệu):** Là bảng thống kê cho thấy từ 216k phim ban đầu, qua từng bước lọc (có rating $\rightarrow$ khớp Wikidata/Wiki $\rightarrow$ đủ `num_votes >= 100`) còn lại chính xác bao nhiêu phim. Đây là số liệu bắt buộc phải báo cáo ở các checkpoint.
3. **Historical Target Encoding `as-of t₀` (Đo sức hút ekip hợp lệ):**
   - Để đo mức độ uy tín của đạo diễn và dàn diễn viên *mà không dùng bất kỳ dữ liệu mạng xã hội lỗi thời hay dữ liệu tương lai nào*: với phim $M$ ra mắt ngày $t_0$, ta nhìn lại quá khứ các phim $M'$ của *cùng đạo diễn/diễn viên đó* có `release_date < t₀` để tính: (a) Đạo diễn đã làm bao nhiêu phim trước đó? (b) Điểm IMDb trung bình các phim trước đó là bao nhiêu? (Nếu là đạo diễn mới tinh chưa có phim nào, đánh dấu cờ `is_debut_director = 1` và điền mean tập train).
4. **Chuẩn hóa & Imputation (Xử lý dữ liệu thiếu):**
   - Ngân sách có thể ghi `"$50 million"`, `"€20M"`, hoặc bị thiếu (`Null`). Phải quy đổi về cùng đơn vị **USD** và **tạo thêm 1 cột cờ `is_budget_missing` (0/1)** — vì bản thân việc *một phim không công bố ngân sách* cũng là tín hiệu rất mạnh (thường là phim kinh phí thấp/indie).
5. **Train-Inference Skew (Lệch giữa lúc học và lúc chạy thật):** Code biến đổi dữ liệu cho 100,000 phim khi train (TV3) và cho 1 phim mới khi chạy web (TV5) **bắt buộc phải dùng chung 1 class (`FeatureTransformer`)**, nếu không model sẽ nhận sai thứ tự cột hoặc sai đơn vị.

---

## 3. Bắt đầu ngay TRƯỚC buổi họp Wave 0 (Pre-Wave-0 Self-Start)

Các file stub trong `src/movierating/preparation/` đã tạo sẵn. Bạn có thể làm **4 việc này ngay hôm nay** mà không phụ thuộc buổi họp chốt Wave 0:

1. **Code [src/movierating/preparation/cleaners.py](../../src/movierating/preparation/cleaners.py):**
   - Hàm `normalize_title("The Dark Knight (2008)") -> "dark knight"`.
   - Hàm `parse_budget_to_usd("$50 million") -> 50000000.0`, `"EUR 10M" -> ~10800000.0`.
   - Hàm `clean_runtime()` giữ giá trị trong `[30, 360]` phút.
2. **Code [src/movierating/preparation/matching.py](../../src/movierating/preparation/matching.py):** Viết trước Entity Resolution 2 tầng trên DataFrame giả lập.
3. **Code [src/movierating/preparation/history_features.py](../../src/movierating/preparation/history_features.py):** Viết trước hàm tính Historical Cast/Crew Features `as-of t₀` dùng DuckDB/Polars window function (`OVER (PARTITION BY nconst ORDER BY start_year, tconst ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)`).
4. **Chạy bộ 3-Tier Pipeline Gate của TV2:** `uv run pytest tests/unit/test_cleaners.py tests/unit/test_matching_logic.py tests/ml_invariants/test_anti_leakage.py -v` để kiểm chứng **Automated Anti-Leakage Test**.

---

## 4. Low-Level Step-by-Step Guide (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Wave 3)

### Wave 1 — Matching, Cleaning & Pipeline trên Sample

- **Bước 1.1: Entity Resolution ([src/movierating/preparation/matching.py](../../src/movierating/preparation/matching.py))**
  - Hoàn thiện `match_imdb_and_wiki(movies_df, wiki_df, fuzzy_threshold=92)`:
    - Bước 1: Join theo `tconst` (`exact_id_match`).
    - Bước 2: Với các dòng Wikipedia chưa có `tconst`, dùng `rapidfuzz.fuzz.token_sort_ratio` trên `(normalized_title, start_year)` với ngưỡng `>= 92`.
    - Xuất 200 dòng ngẫu nhiên từ nhóm fuzzy match ra `data/processed/fuzzy_audit_sample.csv` để kiểm tra thủ công và báo cáo độ chính xác matching.
    - Trả về DataFrame đã ghép + dict `funnel_stats`.

- **Bước 1.2: Làm sạch & Chuẩn hóa ([src/movierating/preparation/cleaners.py](../../src/movierating/preparation/cleaners.py))**
  - Quy đổi `budget_amount` + `budget_currency` sang `budget_usd` (tạo thêm `log_budget_usd = log1p(budget_usd)` và `is_budget_missing`).
  - Lọc `runtime_minutes` trong khoảng `[30, 360]`.
  - Tách tối đa 26 thể loại chuẩn IMDb thành các cột multi-hot (`genre_Drama`, `genre_Action`, ...).

- **Bước 1.3: Tính Historical Cast/Crew Features `as-of t₀` ([src/movierating/preparation/history_features.py](../../src/movierating/preparation/history_features.py))**
  - **Cực kỳ quan trọng (tránh Leakage):**
    - Kết hợp `credits_raw` + `movies_raw` + `rating_snapshots` (lấy `average_rating` mới nhất làm lịch sử cho các phim *đã ra mắt trước đó*).
    - Với mỗi phim mục tiêu tại `as_of_date`: chỉ lấy các phim khác của cùng `nconst` có `other_release_date < as_of_date` (và `other_num_votes >= settings.MIN_NUM_VOTES`).
    - Tính cho **đạo diễn chính (`category == 'director'`)**: `director_prev_movies_count`, `director_prev_avg_rating`.
    - Tính cho **top-3 diễn viên (`category in ('actor', 'actress')`, `ordering <= 3`)**: `cast_top3_prev_avg_rating`, `cast_top3_prev_movies_sum`.

### Wave 2 — Full Feature Table, Text Embeddings & `FeatureTransformer`

- **Bước 2.1: Lọc Cohort & Chặn Leakage ([src/movierating/preparation/cohort.py](../../src/movierating/preparation/cohort.py))**
  - Lọc các phim có `num_votes >= settings.MIN_NUM_VOTES` (mặc định `100`) để lấy nhãn `target_rating` ít nhiễu.
  - Hoàn thiện `assign_temporal_split(df)`: `<= 2023` (`train`), `2024` (`val`), `2025` (`test`), `>= 2026` (`prospective`).
  - Hoàn thiện `assert_no_forbidden_columns(feature_df)`: kiểm tra không chứa cột nào trong `FORBIDDEN_LEAKAGE_COLUMNS`.

- **Bước 2.2: Tạo Text Embeddings cho Plot ([src/movierating/preparation/text_features.py](../../src/movierating/preparation/text_features.py))**
  - Lấy `plot_summary` từ Wikipedia (bản `as-of t₀`). Nếu thiếu, dùng chuỗi `"<primary_title> - <genres>"`.
  - Dùng `sentence-transformers` (`all-MiniLM-L6-v2`) nén thành vector 384 chiều, sau đó dùng `PCA(n_components=16)` (**chỉ fit PCA trên tập `train <= 2023`** rồi transform cho `val/test`) tạo ra 16 cột `plot_emb_0`..`plot_emb_15`.

- **Bước 2.3: Đóng gói `FeatureTransformer` & Kiến trúc Plugin `FeatureBlock` ([ADR-0001](../adr/0001-multi-source-ingestion-and-resolution.md)) *(Đã hoàn thành Wave 2)***
  - **Chuẩn sklearn `fit()` / `transform()` / `fit_transform()` ([transformer.py](../../src/movierating/preparation/transformer.py)):** Vector hóa toàn bộ pipeline static/history/text (bỏ `to_dict(orient="records")`), mã hóa `all-MiniLM-L6-v2` một lượt duy nhất (`single-pass` trong `fit_transform()`), đảm bảo train-serving skew `6.94e-17` trên dữ liệu thật (*Gladiator II*).
  - **Multi-Source Entity Resolution & Survivorship ([matching.py](../../src/movierating/preparation/matching.py)):** Bổ sung `SourceMatchSpec`, `match_external_source()`, `reconcile_sources(require_as_of=True)` ghi nhận nguồn gốc từng trường (`field_provenance`) và tự động loại nguồn `supports_as_of = False` khỏi tầng Silver.
  - **Plugin `FeatureBlock` Protocol (`extra_blocks=[...]` — 0 dòng sửa file core khi thêm nguồn):**
    - [akas_features.py](../../src/movierating/preparation/akas_features.py) (`ImdbAkasFeatureBlock`): mặc định `include_count_features=False` chỉ xuất 7 cột sạch geo/festival (khóa cột đếm có `r_votes = 0.765`).
    - [wikidata_extended_features.py](../../src/movierating/preparation/wikidata_extended_features.py) (`WikidataExtendedFeatureBlock`): mặc định `include_distributor_features=False` chỉ xuất 19 cột sạch (`wd_release_month/sin/cos` từ `MIN(P577)`, `wd_is_franchise`, 10 cột `wd_lang_*`, `wd_ext_budget_*`, `wd_ext_num_companies`), khóa nhóm `P750` có nguy cơ VOD proxy (`r_votes = 0.661`).
  - **Ghi chú tối ưu Wave 3 (Latency Serving):** Hiện `transform_single_movie()` trên `Gladiator II` mất `~1.35s` do quét `people_history_latest.parquet` chưa đánh index; ở Wave 3 cần pre-index dict theo `nconst` khi khởi động FastAPI để hạ xuống `< 60ms`.

### Wave 3 — Tối ưu hiệu năng & Cơ chế linh hoạt (Đã chốt ở Wave 0)
- **Bước 3.1:** Đo thời gian chạy `transform_single_movie()`, đảm bảo `< 2 giây` (cache `all-MiniLM-L6-v2` và PCA model trong RAM khi FastAPI khởi động).
- **Bước 3.2: Quy tắc linh hoạt theo quyết định Wave 0 (Bảo toàn Anti-Leakage & Contract):**
  - **Ngưỡng lọc `MIN_NUM_VOTES = 100`:** Dùng thống nhất để lọc cohort `train/val/test` và lọc lịch sử phim của đạo diễn/diễn viên (`other_num_votes >= settings.MIN_NUM_VOTES`). Tuyệt đối **không** đưa `num_votes` vào vector đặc trưng `X`. Nếu TV3 yêu cầu thử nghiệm `sample_weight = log1p(num_votes)` ở Wave 2, TV2 có thể xuất kèm cột metadata riêng `eval_num_votes` (hoặc giữ ở bảng `rating_snapshots`), nhưng phải đảm bảo `assert_no_forbidden_columns()` vẫn chặn `num_votes` khỏi tập feature đưa vào model.
  - **Tương thích với mốc `T-7` (Prospective 2026) & TMDB Fallback (nếu TV1 kích hoạt):** `FeatureTransformer.transform_single_movie(raw_movie, db_conn)` đọc theo **Raw Data Contract** chuẩn (`as_of_date`, `budget_amount`, `budget_currency`, `plot_summary`), không phụ thuộc việc dữ liệu đến từ Wikipedia hay TMDB fallback. Nhờ đó dù TV1 bật TMDB fallback hay TV4/TV5 truyền phim sắp chiếu `T-7`, pipeline của TV2 không cần sửa đổi kiến trúc.

---

## 5. TDD Plan (3-Tier Pipeline Gate)

Chạy đầy đủ bộ 3 tầng kiểm định của TV2 (`uv run pytest tests/unit/ tests/contracts/test_feature_table_contract.py tests/ml_invariants/ -v`):

| ID | File Test | Nội dung kiểm chứng |
| :--- | :--- | :--- |
| `T2.1` | [tests/unit/test_cleaners.py](../../tests/unit/test_cleaners.py) | `parse_budget_to_usd`, `clean_runtime`, `normalize_title`, multi-hot genres/countries. |
| `T2.2` | [tests/unit/test_matching_logic.py](../../tests/unit/test_matching_logic.py) | Exact `tconst` ưu tiên hơn fuzzy, `match_external_source`, `reconcile_sources(require_as_of=True)`. |
| `T2.3` | [tests/ml_invariants/test_anti_leakage.py](../../tests/ml_invariants/test_anti_leakage.py) | Đổi mạnh rating phim tương lai không làm thay đổi vector feature quá khứ; chặn `FORBIDDEN_LEAKAGE_COLUMNS`. |
| `T2.4` | [tests/ml_invariants/test_train_serving_skew.py](../../tests/ml_invariants/test_train_serving_skew.py) & [test_determinism_idempotency.py](../../tests/ml_invariants/test_determinism_idempotency.py) | `transform_single_movie` khớp batch `< 1e-12`; `fit_transform()` single-pass encode (`call_count == 1`). |
| `T2.5` | [tests/unit/test_imdb_akas_extension.py](../../tests/unit/test_imdb_akas_extension.py) & [test_wikidata_extended.py](../../tests/unit/test_wikidata_extended.py) | Plugin `FeatureBlock` mặc định fail-closed chống proxy leakage + batch-vs-single parity. |

---

## 6. Expected Output & Definition of Done (DoD)

| Giai đoạn | Đầu ra cụ thể | Trạng thái | Người nghiệm thu |
| :--- | :--- | :--- | :--- |
| **Pre-Wave-0 / Wave 1** | `cleaners.py`, `matching.py`, `history_features.py`, Data Funnel nháp | **Hoàn thành** | TV1, TV3 |
| **Wave 2** | `feature_table.parquet` (`54.456` phim: `42.654` train / `5.056` val / `4.278` test / `2.468` prospective) + `FeatureTransformer` + `data_funnel.json` + 2 `FeatureBlock` plugins sạch + báo cáo Ablation `Val 2024` | **Hoàn thành** | TV3, TV4, TV5 |
| **Wave 2.5** | Rebuild `feature_table.parquet` (`92` cột sạch) sau khi TV1 backfill đủ 100% `54.456` phim `wikidata_extended` + `docs/FEATURE_DICTIONARY.md` | **Hoàn thành** | TV3, TV4 |
| **Wave 3** | Pre-index RAM `PeopleHistoryIndex` (`models/people_history_index.joblib`) + fast-path `FeatureBlock`: hạ `transform_single_movie()` từ `1.187 ms` xuống `~66 ms` (`0.08 ms` lookup) | **Hoàn thành** | TV5 |

---

## 7. Kịch bản bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm loại bỏ `num_votes`, `worldwide_gross`, `awards` khỏi tập feature?"*
   - **Trả lời:** Vì bài toán thực tế là dự đoán phim *trước khi ra rạp (`t₀`)*. Doanh thu, giải thưởng và hàng nghìn lượt vote chỉ phát sinh *sau* khi phim đã chiếu nhiều tuần. Dùng chúng là Data Leakage; nhóm thay bằng các đặc trưng hợp lệ tại `t₀` như lịch sử đạo diễn/diễn viên trước đó và nội dung tóm tắt.
2. **Hội đồng hỏi:** *"Làm sao chắc chắn việc ghép dữ liệu giữa IMDb và Wikipedia không ghép nhầm phim trùng tên?"*
   - **Trả lời:** Nhóm ưu tiên ghép tầng 1 qua mã định danh duy nhất `tconst` (thuộc tính `P345` trên Wikidata), chỉ dùng fuzzy tên + năm làm fallback cho phần thiếu và kiểm tra thủ công 200 mẫu ngẫu nhiên để báo cáo độ chính xác.
3. **Hội đồng hỏi:** *"Tại sao phải lọc `num_votes >= 100` mới đưa vào train/test?"*
   - **Trả lời:** Các phim dưới 100 lượt vote thường có điểm cực đoan và độ nhiễu rất cao. Ngưỡng $\ge 100$ giúp giữ lại tập nhãn ổn định mà vẫn đảm bảo kích thước mẫu lớn cho huấn luyện.
4. **Hội đồng hỏi:** *"Đạo diễn/diễn viên mới tinh chưa có phim nào trước đó thì xử lý sao?"*
   - **Trả lời:** Nhóm ghi `prev_movies_count = 0`, để giá trị thiếu cho `prev_avg_rating` (hoặc điền mean tập train) kèm cột cờ nhị phân `is_debut_director = 1` để mô hình Gradient Boosting tự học đặc thù của người mới.
