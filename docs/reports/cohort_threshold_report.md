# TV2 Cohort Threshold & Label Stability Audit (`MIN_NUM_VOTES = 100`)

> **Phạm vi:** Toàn bộ **126,036 phim** điện ảnh (`titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`) có rating trong `data/processed/movierating.duckdb`.  
> **Vai trò sở hữu:** TV2 — Data Preparation & Quality Governance (giải trình định lượng quyết định cắt cohort tại `MIN_NUM_VOTES = 100` trong `src/movierating/preparation/cohort.py`).  
> **Artifact đi kèm:** `cohort_threshold_audit.csv` | `cohort_threshold_tradeoff.csv` | `cohort_threshold_audit.json` | `cohort_threshold_audit.png`

---

## Tóm tắt kết luận (Executive Summary)

Quyết định lọc `numVotes >= 100` loại bỏ **71,580 phim (56.79%)** và giữ lại **54,456 phim (43.21%)** không phải là chọn cảm tính, mà dựa trên **3 bằng chứng định lượng rõ rệt ngay tại điểm gãy `100 votes`**:

1. **Điểm gãy cấu trúc nhãn tại mốc `100 votes`:** Ngay khi vượt qua `99 → 100` votes (`50–99` sang `100–249`), điểm trung bình rơi đột ngột **-0.608 điểm** (`6.238 → 5.630`) và tỉ lệ phim điểm "siêu cao" `≥ 8.5` giảm **gần 3 lần** (`6.02% → 2.15%`). Dưới 100 votes, nhãn bị thổi phồng mạnh bởi nhóm vote nhỏ lẻ (người thân/ê-kíp làm phim) với sai số chuẩn lý thuyết lớn (`SE = 0.24 – 0.58` điểm).
2. **Điểm cân bằng Pareto giữa Độ sạch nhãn và Độ phủ thời gian:** Hạ xuống `50` kéo toàn bộ cụm nhiễu `50–99` vào tập học; nâng lên `250 / 500 / 1000` làm tập đánh giá phim mới (`Val 2024`, `Test 2025`) mất **35% – 67%** mẫu trong khi độ lệch chuẩn và tỉ lệ điểm cực đoan chỉ cải thiện rất ít.
3. **Bảo vệ trực tiếp nhóm feature lịch sử mạnh nhất (`history_features`):** Nếu không lọc `min_num_votes = 100` khi tính `director_prev_avg_rating`, có tới **68.5%** số phim bị gán mác "đạo diễn điểm ≥ 8.5" là **ảo** (chỉ dựa trên phim `< 100 votes`), và **8.59%** (1,795 phim) đạo diễn đã có lịch sử chuẩn bị lệch điểm quá khứ từ **≥ 0.5 điểm** trở lên.

![TV2 Cohort Threshold & Label Stability Audit](cohort_threshold_audit.png)

---

## 1. Kiểm định độ ổn định nhãn theo từng khoảng `numVotes` (Vote-Bin Audit)

Tổng hợp `< 100` vs `>= 100`:
* **`< 100 votes`:** 71,580 phim (56.79%) | Trung vị = **23** votes | Mean = **6.579** | Std = **1.559** | Điểm cực đoan (`≤ 2.5` hoặc `≥ 8.5`) = **11.82%**
* **`>= 100 votes`:** 54,456 phim (43.21%) | Trung vị = **474** votes | Mean = **5.785** | Std = **1.394** | Điểm cực đoan = **3.47%** (giảm **3.4 lần**)

| Khoảng `numVotes` | Số phim | Tỉ lệ (%) | Trung vị votes | Mean rating | Median | Std | Điểm cực đoan (`≤2.5` / `≥8.5`) | Tỉ lệ `≥ 8.5` (%) | SE lý thuyết ($\approx 2/\sqrt{n}$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5–19` | 31,066 | 24.65% | 12 | **6.834** | 7.0 | **1.560** | **15.43%** | **14.04%** | **0.577** |
| `20–49` | 24,754 | 19.64% | 30 | **6.478** | 6.7 | **1.549** | **10.30%** | **8.69%** | **0.365** |
| `50–99` | 15,760 | 12.50% | 69 | **6.238** | 6.3 | **1.486** | **7.10%** | **6.02%** | **0.241** |
| **`100–249`** | **17,389** | **13.80%** | **154** | **5.630** | **5.7** | **1.475** | **4.53%** | **2.15%** | **0.161** |
| `250–499` | 10,525 | 8.35% | 345 | 5.575 | 5.7 | 1.429 | 3.84% | 1.48% | 0.108 |
| `500–999` | 8,144 | 6.46% | 688 | 5.723 | 5.9 | 1.403 | 3.98% | 1.93% | 0.076 |
| `1000–4999` | 11,750 | 9.32% | 1,906 | 5.955 | 6.1 | 1.297 | 2.43% | 1.57% | 0.046 |
| `5000+` | 6,648 | 5.27% | 14,670 | 6.298 | 6.4 | 1.079 | 1.29% | 0.75% | 0.017 |

**Nhận xét:** Mốc **`100`** là ranh giới rơi dốc rõ rệt nhất về cả độ lệch dương của `mean_rating` (`6.238 → 5.630`) lẫn tỉ lệ điểm cao bất thường `≥ 8.5` (`6.02% → 2.15%`). Sau mốc `100`, tỉ lệ cực đoan đi ngang (`4.53% → 3.84% → 3.98%`) và phân phối phản ánh đúng thị hiếu khán giả đại chúng (phim càng nhiều vote sau này có điểm tăng nhẹ trở lại theo hiệu ứng chất lượng thực tế của phim phổ biến, đồng thời `std` giảm đều về `1.079`).

---

## 2. Đánh đổi Chất lượng nhãn vs Độ phủ Temporal Split (Tại sao chọn `100` chứ không phải `50` hay `500`?)

| Ngưỡng `T` (`numVotes >= T`) | Tổng giữ lại | Giữ lại (%) | `Train (≤2023)` | `Val (2024)` | `Test (2025)` | `Prospective (2026+)` | Mean | Std | Điểm cực đoan (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `>= 1` | 126,036 | 100.00% | 95,861 | 11,986 | 10,932 | 7,257 | 6.236 | 1.541 | 8.21% |
| `>= 20` | 94,970 | 75.35% | 73,158 | 9,028 | 7,888 | 4,896 | 6.041 | 1.483 | 5.85% |
| `>= 50` | 70,216 | 55.71% | 54,460 | 6,640 | 5,703 | 3,413 | 5.887 | 1.428 | 4.28% |
| **`>= 100` (Chọn)** | **54,456** | **43.21%** | **42,654** | **5,056** | **4,278** | **2,468** | **5.785** | **1.394** | **3.47%** |
| `>= 250` | 37,067 | 29.41% | 29,333 | 3,313 | 2,793 | 1,628 | 5.857 | 1.348 | 2.96% |
| `>= 500` | 26,542 | 21.06% | 21,024 | 2,354 | 1,951 | 1,213 | 5.969 | 1.298 | 2.62% |
| `>= 1000` | 18,398 | 14.60% | 14,490 | 1,621 | 1,391 | 896 | 6.079 | 1.234 | 2.02% |

* **Không chọn `T = 50`:** Kéo theo 15,760 phim cụm `50–99` có tỉ lệ điểm `≥ 8.5` cao gấp gần 3 lần cụm `100–249`, làm lệch phân phối nhãn của cả tập train và val.
* **Không chọn `T = 500` hoặc `1000`:** `Val 2024` bị giảm mạnh còn `2,354` (hoặc `1,621`), `Test 2025` chỉ còn `1,951` (hoặc `1,391`) — tức mất **54%–67%** dữ liệu phim mới 2025 và làm thiên lệch tập đánh giá về nhóm phim thương mại lớn, trong khi tỉ lệ điểm cực đoan chỉ giảm thêm `0.85%–1.45%`.

---

## 3. Tác động lan truyền sang `history_features` (History Pollution Audit)

Đối chứng `compute_director_history_asof` trên 54,069 phim có đạo diễn trong cohort với 2 cấu hình `min_num_votes = 1` vs `min_num_votes = 100`:

| Chỉ số kiểm chứng | `min_num_votes = 1` (Không lọc) | `min_num_votes = 100` (Chuẩn TV2) | Tác động nhiễm nhiễu |
| :--- | ---: | ---: | :--- |
| Phim có lịch sử đạo diễn trước đó | 24,287 | 20,895 | **3,392 phim** chỉ có lịch sử từ phim `< 100` votes (điểm TB bị thổi lên **6.427**) |
| Phim bị gán `director_prev_avg_rating >= 8.5` | **254** | **80** | **68.5%** trường hợp "đạo diễn điểm ≥ 8.5" là ảo (185 phim chỉ từ phim `< 100` votes) |
| Đạo diễn đã có lịch sử chuẩn bị lệch `≥ 0.5` điểm | — | — | **1,795 / 20,895 phim (8.59%)** bị kéo lệch lịch sử `≥ 0.5` điểm khi trộn phim `< 100` votes |

**Kết luận:** Ngưỡng `MIN_NUM_VOTES = 100` bắt buộc phải áp dụng nhất quán ở **cả 2 vị trí** — lọc cohort (`filter_valid_cohort`) và tính lịch sử nhân sự (`compute_director_history_asof` / `compute_cast_history_asof`) — để đảm bảo cả nhãn $y$ lẫn feature lịch sử $X$ không bị méo bởi các phim có quá ít lượt đánh giá.
