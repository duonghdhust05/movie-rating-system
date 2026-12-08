# Feature Description — IMDb Processed Dataset (TV2 → TV3)

> **File dữ liệu:** `data/processed/imdb_processed.parquet` (1.10 MB) | `data/processed/imdb_processed.csv` (5.85 MB)  
> **Nguồn đầu vào:** 16 cột chuẩn IMDb (`data/processed/imdb_tv1_tv2_fields_votes100.csv`, xuất từ 4 file `.tsv.gz` chính chủ IMDb qua `movierating.duckdb`)  
> **Đơn vị quan sát (Granularity):** 1 dòng = 1 bộ phim (`tconst` duy nhất 100%)  
> **Kích thước:** **54,456** dòng × **38 cột** (**5 cột Metadata** + **33 cột Feature `X`**)  
> **Điều kiện lọc Cohort:** `titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`, `numVotes >= 100`, `averageRating ∈ [1.0, 10.0]`

---

## 1. Phân bố Temporal Split (Chống rò rỉ theo thời gian)

| Split | Phạm vi năm (`release_year`) | Số lượng phim | Tỉ lệ | Mục đích sử dụng |
| :--- | :--- | ---: | ---: | :--- |
| `train` | `2015 – 2023` | 42,654 | 78.33% | Huấn luyện mô hình |
| `val` | `2024` | 5,056 | 9.28% | Chọn mô hình, ablation, tinh chỉnh siêu tham số |
| `test` | `2025` | 4,278 | 7.86% | Đánh giá cuối cùng (hold-out) |
| `prospective` | `2026+` | 2,468 | 4.53% | Theo dõi thực tế tiền phát hành / hậu triển khai |

---

## 2. Nhóm cột Metadata (5 cột — KHÔNG đưa vào ma trận `X`)

Các cột này chỉ dùng cho định danh, chia tập, gán nhãn mục tiêu và đánh giá. Pipeline khóa cứng bằng `assert_no_forbidden_columns()` để chặn lọt vào tập đặc trưng đầu vào `X`.

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Nguồn gốc & Vai trò |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 1 | `tconst` | `string` | 0.00% | 54,456 giá trị duy nhất (`tt...`) | Khóa định danh IMDb của phim. |
| 2 | `release_year` | `int64` | 0.00% | `2015 – 2026` (TB `2020.32`) | Đổi tên từ `startYear`; dùng chia Temporal Split. |
| 3 | `split` | `string` | 0.00% | `train`, `val`, `test`, `prospective` | Sinh từ `release_year` qua `assign_temporal_split()`. |
| 4 | `target_rating` | `float64` | 0.00% | `1.0 – 10.0` (TB `5.785`) | Đổi tên từ `averageRating` — **biến mục tiêu $y$ cần dự đoán**. |
| 5 | `eval_num_votes` | `int64` | 0.00% | `100 – 1,739,613` (TB `6,846`) | Đổi tên từ `numVotes` — chỉ dùng phân tích lát cắt đánh giá hoặc `sample_weight`; **cấm đưa vào `X`** (leakage hậu chiếu). |

---

## 3. Nhóm cột Feature `X` (33 cột — Hợp lệ tại thời điểm tiền phát hành `t₀`)

### 3.1. Đặc trưng thời lượng (1 cột)

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Logic xử lý (`preparation`) |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 1 | `runtime_minutes` | `float64` | 1.31% | `30.0 – 359.0` (TB `101.81`) | Từ `runtimeMinutes`: ép kiểu số, làm tròn và gán `NaN` cho các ngoại lai ngoài khoảng hợp lệ `[30, 360]` phút. |

### 3.2. Đặc trưng thể loại — Multi-Hot Encoding (26 cột)

Tách từ chuỗi đa thể loại `genres` (ví dụ `"Action,Adventure,Sci-Fi"`) sang 26 cột nhị phân `0/1` (`int64`, không có giá trị thiếu) ứng với danh mục thể loại chuẩn `IMDB_GENRES`. Một phim có thể mang giá trị `1` ở nhiều cột cùng lúc (thường 1–3 thể loại).

| # | Tên cột | Kiểu | Tỉ lệ `= 1` (%) | Ghi chú |
| :-: | :--- | :--- | ---: | :--- |
| 2 | `genre_Action` | `int64` | 12.79% | Phim hành động |
| 3 | `genre_Adventure` | `int64` | 6.68% | Phim phiêu lưu |
| 4 | `genre_Animation` | `int64` | 3.06% | Phim hoạt hình |
| 5 | `genre_Biography` | `int64` | 4.91% | Phim tiểu sử |
| 6 | `genre_Comedy` | `int64` | 27.03% | Phim hài |
| 7 | `genre_Crime` | `int64` | 9.82% | Phim hình sự / tội phạm |
| 8 | `genre_Documentary` | `int64` | 12.88% | Phim tài liệu (thường có điểm trung bình cao hơn mặt bằng chung) |
| 9 | `genre_Drama` | `int64` | 47.13% | Phim chính kịch (phổ biến nhất) |
| 10 | `genre_Family` | `int64` | 4.48% | Phim gia đình |
| 11 | `genre_Fantasy` | `int64` | 4.00% | Phim giả tưởng |
| 12 | `genre_Film_Noir` | `int64` | 0.00% | Giữ cố định để đồng nhất schema 26 thể loại IMDb |
| 13 | `genre_Game_Show` | `int64` | 0.00% | Giữ cố định để đồng nhất schema 26 thể loại IMDb |
| 14 | `genre_History` | `int64` | 3.49% | Phim lịch sử |
| 15 | `genre_Horror` | `int64` | 13.90% | Phim kinh dị (thường có điểm trung bình thấp hơn mặt bằng chung) |
| 16 | `genre_Music` | `int64` | 2.79% | Phim âm nhạc |
| 17 | `genre_Musical` | `int64` | 0.81% | Phim nhạc kịch |
| 18 | `genre_Mystery` | `int64` | 6.65% | Phim trinh thám / bí ẩn |
| 19 | `genre_News` | `int64` | 0.08% | Phim thời sự / phóng sự |
| 20 | `genre_Romance` | `int64` | 10.83% | Phim lãng mạn |
| 21 | `genre_Sci_Fi` | `int64` | 3.74% | Phim khoa học viễn tưởng |
| 22 | `genre_Short` | `int64` | 0.00% | Bằng 0 vì cohort lọc `titleType = 'movie'`; giữ cố định schema |
| 23 | `genre_Sport` | `int64` | 1.93% | Phim thể thao |
| 24 | `genre_Talk_Show` | `int64` | 0.01% | Talk show điện ảnh |
| 25 | `genre_Thriller` | `int64` | 15.95% | Phim giật gân |
| 26 | `genre_War` | `int64` | 1.27% | Phim chiến tranh |
| 27 | `genre_Western` | `int64` | 0.44% | Phim miền Tây |

### 3.3. Đặc trưng lịch sử Đạo diễn & Top-3 Diễn viên `as-of t₀` (6 cột)

Tổng hợp từ bảng nhân sự (`nconst`, `ordering`, `category`) kết hợp lịch sử điểm các phim **đã phát hành trước đó nghiêm ngặt** (`prev_start_year < current_start_year`) và đạt chuẩn `numVotes >= 100` (qua `compute_director_history_asof` và `compute_cast_history_asof`). Cơ chế này đảm bảo **không rò rỉ thông tin từ chính bộ phim đang xét hay phim tương lai**.

| # | Tên cột | Kiểu dữ liệu | Thiếu (%) | Miền giá trị thực tế | Logic tính & Ý nghĩa |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 28 | `director_prev_movies_count` | `int64` | 0.00% | `0 – 40` (TB `1.01`) | Tổng số phim hợp lệ trước đó của đạo diễn (`category = 'director'`). |
| 29 | `director_prev_avg_rating` | `float64` | 61.63% | `1.00 – 9.30` (TB `5.796`) | Điểm IMDb trung bình các phim trước đó của đạo diễn; `NaN` nếu là đạo diễn mới (chưa có phim trước trong cohort). |
| 30 | `is_debut_director` | `int64` | 0.00% | `0 / 1` (61.63% là `1`) | Cờ nhị phân `= 1` khi `director_prev_movies_count == 0`, giúp mô hình phân biệt thiếu dữ liệu do đạo diễn mới. |
| 31 | `cast_top3_prev_movies_sum` | `int64` | 0.00% | `0 – 239` (TB `9.36`) | Tổng số phim hợp lệ trước đó của tối đa 3 diễn viên chính (`category ∈ {'actor', 'actress'}`, chọn theo `ordering` nhỏ nhất). |
| 32 | `cast_top3_prev_avg_rating` | `float64` | 30.73% | `1.10 – 9.40` (TB `5.701`) | Điểm IMDb trung bình lịch sử của top 3 diễn viên chính; `NaN` nếu cả 3 đều chưa có phim trước trong cohort. |
| 33 | `is_debut_cast` | `int64` | 0.00% | `0 / 1` (30.73% là `1`) | Cờ nhị phân `= 1` khi `cast_top3_prev_movies_sum == 0`. |

---

## 4. Truy vết từ 16 cột thô ban đầu (Lineage Summary)

| Nhóm cột gốc (16 cột) | Xử lý trong `preparation` | Lý do |
| :--- | :--- | :--- |
| `tconst`, `startYear`, `averageRating`, `numVotes` | Chuyển thành 5 cột Metadata (`tconst`, `release_year`, `split`, `target_rating`, `eval_num_votes`) | Tách rõ khóa định danh, split, nhãn $y$ và biến chỉ dùng đánh giá; chặn leakage. |
| `runtimeMinutes` | Làm sạch thành `runtime_minutes` (1 cột) | Loại giá trị bất thường ngoài `[30, 360]` phút. |
| `genres` | Mở rộng thành 26 cột `genre_*` | Mã hóa đa nhãn cho mô hình bảng. |
| `nconst`, `ordering`, `category` | Nén từ dạng 1-N thành 6 cột lịch sử `as-of t₀` | Biến mã định danh nhân sự thành tín hiệu năng lực quá khứ có tính tổng quát hóa. |
| `titleType`, `isAdult` | Loại bỏ | Hằng số (100% `'movie'` và `0`), phương sai bằng 0. |
| `primaryTitle`, `originalTitle` | Loại bỏ | Chuỗi định danh gần như duy nhất cho mỗi phim, gây học vẹt trên mô hình bảng. |
| `primaryName`, `birthYear`, `primaryProfession` | Loại bỏ khỏi bộ 33 cột lõi | Thuộc tính mức cá nhân 1-N chưa nằm trong contract lõi TV2 → TV3 (có thể mở rộng thêm feature tuổi đạo diễn/diễn viên ở vòng cải tiến sau). |

---

## 5. Lưu ý kỹ thuật khi TV3 sử dụng bộ dữ liệu

* **Tách `X` và `y`:** Dùng trực tiếp `extract_feature_matrix(df)` trong `src/movierating/preparation/cohort.py` để lấy đúng 33 cột `X` sạch và tự động kiểm tra chống leakage.
* **Xử lý `NaN`:** Có 3 cột feature chứa `NaN` có chủ đích (`runtime_minutes`: 1.31%, `director_prev_avg_rating`: 61.63%, `cast_top3_prev_avg_rating`: 30.73%).
  * **LightGBM / XGBoost / CatBoost:** Xử lý `NaN` nguyên bản (native) kết hợp cùng 2 cờ `is_debut_director`, `is_debut_cast` — không cần impute.
  * **RandomForest / Linear Models:** Bắt buộc bọc `SimpleImputer(strategy="median")` trong `sklearn.pipeline.Pipeline` và chỉ `fit` trên tập `train` (`split == 'train'`).
