# Feature Description — IMDb Processed Dataset (TV2 → TV3 / Jina + TabM)

> **File dữ liệu:** `data/processed/imdb_processed.parquet` (8.22 MB) | `data/processed/imdb_processed.csv` (23.01 MB)  
> **Schema khóa cứng:** `data/processed/imdb_feature_schema.json` (đồng bộ 100% với Cell 6 của `notebooks/IMDb_Rating_Jina_TabM.ipynb`)  
> **Nguồn đầu vào:** 16 trường chuẩn IMDb (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots` từ 4 file `.tsv.gz` chính chủ IMDb qua `movierating.duckdb`)  
> **Đơn vị quan sát (Granularity):** 1 dòng = 1 bộ phim (`tconst` duy nhất 100%)  
> **Kích thước:** **54,456** dòng × **45 cột** (**5 cột Metadata** + **38 cột Tabular Feature `X`** + **2 cột Raw Text**)  
> **Điều kiện lọc Cohort:** `titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`, `numVotes >= 100`, `averageRating ∈ [1.0, 10.0]`

---

## 1. Phân bố Temporal Split (Chống rò rỉ theo thời gian)

| Split | Phạm vi năm (`release_year`) | Số lượng phim | Tỉ lệ | Mục đích sử dụng |
| :--- | :--- | ---: | ---: | :--- |
| `train` | `2015 – 2023` | 42,654 | 78.33% | Huấn luyện mô hình |
| `val` | `2024` | 5,056 | 9.28% | Chọn mô hình, EDA/feature selection, early stopping |
| `test` | `2025` | 4,278 | 7.86% | Đánh giá cuối cùng (hold-out) |
| `prospective` | `2026+` | 2,468 | 4.53% | Theo dõi thực tế tiền phát hành / hậu triển khai |

*(Tùy chọn `--demo-limit N` trong CLI `movierating.preparation.transformer` cho phép gắn thêm tối đa `N` phim chưa đủ điều kiện năm `> 2025` với `split = 'demo'`, `target_rating = NaN`; mặc định `demo_limit = 0` để giữ 0% thiếu nhãn.)*

---

## 2. Nhóm cột Metadata (5 cột — KHÔNG đưa vào ma trận `X`)

Các cột này chỉ dùng cho định danh, chia tập, gán nhãn mục tiêu và đánh giá. Pipeline khóa cứng bằng `assert_no_forbidden_columns()` để chặn lọt vào tập đặc trưng đầu vào `X`.

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Nguồn gốc & Vai trò |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 1 | `tconst` | `string` | 0.00% | 54,456 giá trị duy nhất (`tt...`) | Khóa định danh IMDb của phim. |
| 2 | `release_year` | `int64` | 0.00% | `2015 – 2026` (TB `2020.32`) | Đổi tên từ `startYear`; dùng chia Temporal Split. |
| 3 | `split` | `object` | 0.00% | `train`, `val`, `test`, `prospective` | Sinh từ `release_year` qua `assign_temporal_split()`. |
| 4 | `target_rating` | `float64` | 0.00% | `1.0 – 10.0` (TB `5.785`) | Đổi tên từ `averageRating` — **biến mục tiêu $y$ cần dự đoán**. |
| 5 | `eval_num_votes` | `int64` | 0.00% | `100 – 1,739,613` (TB `6,846`) | Đổi tên từ `numVotes` — chỉ dùng phân tích lát cắt đánh giá hoặc `sample_weight`; **cấm đưa vào `X`** (leakage hậu chiếu). |

---

## 3. Nhóm cột Tabular Feature `X` (38 cột — Hợp lệ tại thời điểm tiền phát hành `t₀`)

### 3.1. Đặc trưng thời lượng (1 cột)

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Logic xử lý (`preparation`) |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 1 | `runtime_minutes` | `float64` | 1.31% | `30.0 – 359.0` (TB `101.81`) | Từ `runtimeMinutes`: giữ giá trị trong khoảng hợp lệ `[30, 360]` phút rồi làm tròn; ngoài khoảng gán `NaN`. |

### 3.2. Đặc trưng thể loại — Multi-Hot Encoding (26 cột)

Tách từ chuỗi đa thể loại `genres` (ví dụ `"Action,Adventure,Sci-Fi"`) sang 26 cột nhị phân `0/1` (`int64`, không có giá trị thiếu) ứng với danh mục thể loại chuẩn `IMDB_GENRES`:

`genre_Action`, `genre_Adventure`, `genre_Animation`, `genre_Biography`, `genre_Comedy`, `genre_Crime`, `genre_Documentary`, `genre_Drama`, `genre_Family`, `genre_Fantasy`, `genre_Film_Noir`, `genre_Game_Show`, `genre_History`, `genre_Horror`, `genre_Music`, `genre_Musical`, `genre_Mystery`, `genre_News`, `genre_Romance`, `genre_Sci_Fi`, `genre_Short`, `genre_Sport`, `genre_Talk_Show`, `genre_Thriller`, `genre_War`, `genre_Western`.

### 3.3. Đặc trưng lịch sử Đạo diễn & Top-3 Diễn viên `as-of t₀` (6 cột)

Tổng hợp từ bảng nhân sự (`nconst`, `ordering`, `category`) kết hợp lịch sử điểm các phim **đã phát hành trước đó nghiêm ngặt** (`prev_release_year < current_release_year`), `averageRating ∈ [1.0, 10.0]` và `numVotes >= 100`. Đạo diễn chọn theo `credit_rank = 1` (`ORDER BY min(coalesce(ordering, 2147483647)), nconst`); Top-3 diễn viên chọn `credit_rank <= 3` và tính **trung bình có trọng số theo số phim trước đó** (`sum(prev_sum) / sum(prev_n)`), khớp tuyệt đối (`atol=1e-12`) với Cell 6 của `notebooks/IMDb_Rating_Jina_TabM.ipynb`.

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Logic tính & Ý nghĩa |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 28 | `director_prev_movies_count` | `int64` | 0.00% | `0 – 35` (TB `0.949`) | Số phim hợp lệ trước đó của đạo diễn chính (`credit_rank = 1`). |
| 29 | `director_prev_avg_rating` | `float64` | 62.66% | `1.00 – 9.30` (TB `5.799`) | Điểm IMDb TB các phim trước đó của đạo diễn chính; `NaN` nếu là đạo diễn mới. |
| 30 | `is_debut_director` | `int64` | 0.00% | `0 / 1` (62.66% là `1`) | Cờ nhị phân `= 1` khi `director_prev_movies_count == 0`. |
| 31 | `cast_top3_prev_movies_sum` | `int64` | 0.00% | `0 – 239` (TB `9.362`) | Tổng số phim hợp lệ trước đó của tối đa 3 diễn viên chính (`actor`/`actress`, `credit_rank <= 3`). |
| 32 | `cast_top3_prev_avg_rating` | `float64` | 30.73% | `1.10 – 9.40` (TB `5.694`) | Điểm IMDb TB **có trọng số** (`sum(prev_sum) / sum(prev_n)`) của top-3 diễn viên; `NaN` nếu cả 3 chưa có phim trước. |
| 33 | `is_debut_cast` | `int64` | 0.00% | `0 / 1` (30.73% là `1`) | Cờ nhị phân `= 1` khi `cast_top3_prev_movies_sum == 0`. |

### 3.4. Đặc trưng tuổi nhân sự tại thời điểm phát hành (5 cột — `AGE_COLUMNS`)

Tính từ `release_year - birth_year` (từ `people_raw`), chỉ giữ giá trị hợp lệ trong `[0, 110]`; ngoài khoảng hoặc thiếu `birth_year` gán `NaN`.

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Logic tính & Ý nghĩa |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 34 | `director_age` | `float64` | 61.30% | `10.0 – 109.0` (TB `47.581`) | Tuổi đạo diễn chính (`credit_rank = 1`) khi phim phát hành. |
| 35 | `writer_age` | `float64` | 70.45% | `13.0 – 110.0` (TB `47.841`) | Tuổi biên kịch chính (`role = 'writer'`, `credit_rank = 1`) khi phim phát hành. |
| 36 | `cast_top3_avg_age` | `float64` | 28.77% | `6.0 – 110.0` (TB `42.502`) | Tuổi trung bình của top-3 diễn viên chính có `birth_year` hợp lệ. |
| 37 | `cast_top3_min_age` | `float64` | 28.77% | `5.0 – 110.0` (TB `36.320`) | Tuổi nhỏ nhất trong top-3 diễn viên chính. |
| 38 | `cast_top3_max_age` | `float64` | 28.77% | `6.0 – 110.0` (TB `49.029`) | Tuổi lớn nhất trong top-3 diễn viên chính. |

---

## 4. Nhóm cột Raw Text (2 cột — Phục vụ Jina v5 Nano bên trong Model TV3)

TV2 **không bỏ các trường string và không tự thực hiện text embedding** ở tầng Data Preparation. Thay vào đó, TV2 đóng gói nguyên trạng ngữ nghĩa từ `primaryTitle`, `originalTitle`, `genres`, `primaryName`, `primaryProfession` thành 2 cột văn bản có cấu trúc (0% null) khớp tuyệt đối định dạng Cell 6 để truyền thẳng vào `IMDbRatingPredictor.predict()` của TV3:

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Định dạng chuẩn |
| :-: | :--- | :--- | ---: | :--- |
| 39 | `primary_title` | `string` | 0.00% | `coalesce(primaryTitle, 'Unknown')` |
| 40 | `movie_text` | `string` | 0.00% | `Title: <primaryTitle> \| Original title: <originalTitle> \| Genres: <genres> \| Director: <director_text> \| Writer: <writer_text> \| Cast: <cast_text>` (mỗi nhân sự dạng `primaryName (primaryProfession)` hoặc `primaryName` nếu thiếu nghề; top-3 cast ngăn cách bằng `; `; giá trị thiếu dùng `'Unknown'`). |

---

## 5. Truy vết từ 16 trường thô ban đầu (Lineage Summary)

| Nhóm cột gốc (16 trường) | Xử lý trong `preparation` | Lý do |
| :--- | :--- | :--- |
| `tconst`, `startYear`, `averageRating`, `numVotes` | 5 cột Metadata (`tconst`, `release_year`, `split`, `target_rating`, `eval_num_votes`) | Tách rõ khóa định danh, split, nhãn $y$ và biến đánh giá; chặn leakage. |
| `runtimeMinutes` | Làm sạch thành `runtime_minutes` (1 cột) | Loại ngoại lai ngoài `[30, 360]` phút. |
| `genres` | 26 cột multi-hot `genre_*` + giữ nguyên trong `movie_text` | Vừa cấp tín hiệu bảng rõ ràng vừa giữ ngữ nghĩa thể loại cho text encoder. |
| `nconst`, `ordering`, `category` | 6 cột lịch sử `as-of t₀` + xếp hạng chọn `director` (rank 1), `writer` (rank 1), `cast` (top 3) | Nén quan hệ 1-N chống leakage & đồng bộ thứ tự credit với model TV3. |
| `birthYear` | 5 cột tuổi nhân sự `AGE_COLUMNS` trong `[0, 110]` | Tín hiệu kinh nghiệm/nhóm tuổi nhân sự tiền phát hành. |
| `primaryTitle`, `originalTitle`, `primaryName`, `primaryProfession` | Ghép thành `primary_title` và `movie_text` | Giữ trọn thông tin string theo yêu cầu TV3 để `IMDbRatingPredictor` chạy frozen Jina v5 Nano embedding ở bước model inference. |
| `titleType`, `isAdult` | Lọc cohort (`'movie'`, `0`) rồi loại khỏi `X` | Hằng số phương sai 0 sau lọc cohort. |

---

## 6. Lưu ý kỹ thuật khi sử dụng ở TV3 / TV4 / TV5

* **Tách ma trận `X`:**
  * Mô hình bảng thuần (LightGBM / XGBoost / CatBoost / Ridge): dùng `extract_feature_matrix(df)` (mặc định `include_text=False`) → đúng **38 cột số**.
  * Mô hình đa phương thức TV3 (`IMDbRatingPredictor.predict(movies)` — `E02_Jina_TabM` / `E01_TabM`): dùng `extract_feature_matrix(df, include_text=True)` (batch) hoặc trực tiếp output của `FeatureTransformer.transform_single_movie()` (serving) → đúng **40 cột** (38 tabular + `primary_title` + `movie_text`).
* **Tiền xử lý cấp mô hình (đã nằm trong artifact TV3):** Lọc 38 → 32 cột EDA, sinh 3 cờ thiếu (`is_runtime_missing`, `is_director_age_missing`, `is_cast_age_missing`), median imputation, z-score standardization và Jina v5 Nano embedding (256 chiều) được thực hiện bên trong `IMDbRatingPredictor` bằng `tabular_preprocessing.npz` và `text_preprocessing.npz` — **không fit lại ở bước serving**.
