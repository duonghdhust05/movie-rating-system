# Master Guide & Pre-Wave-0 Self-Start (2026–2027)

> **Dành cho ai?** Toàn bộ 5 thành viên dự án **Movie Rating Prediction System** — đặc biệt là những bạn lần đầu làm dự án Data Science/ML hoặc chưa quen kiến trúc hệ thống.
> **Tài liệu đặc tả chuẩn (FR/NFR/RTM):** Xem [SRS.md](../SRS.md) để nắm đầy đủ 27 Yêu cầu Chức năng, 21 Yêu cầu Phi Chức năng và tiêu chí nghiệm thu của từng thành viên.
> **Mục tiêu:** Đọc xong tài liệu này, bạn có thể **tự cài đặt môi trường, hiểu rõ toàn bức tranh dự án, biết chính xác mình làm gì ngay hôm nay (trước cả buổi họp chốt Wave 0)** và cách phối hợp với 4 người còn lại trên cùng một cấu trúc repository thống nhất.
>
> **Cập nhật phạm vi chính thức (2026-12-08 — Kế hoạch 1-Config IMDb 33 Features):**
> Toàn nhóm chốt chạy duy nhất 1 cấu hình dữ liệu chuẩn từ **`data/processed/imdb_processed.parquet` / `.csv`** (54,456 phim × 33 features IMDb sạch, xem [feature_description.md](../feature_description.md) và bằng chứng ngưỡng `>= 100` tại [cohort_threshold_report.md](../reports/cohort_threshold_report.md)); không chạy Ablation đa nguồn. Toàn bộ kế hoạch và thành quả đa nguồn cũ (Wikipedia/Wikidata/AKAs/TMDB/92 features) đã được lưu trữ nguyên trạng tại `expired/`.

---

## Phần A — High-Level: Dự án này làm gì? (Giải thích từ con số 0)

### 1. Bài toán thực tế bằng ngôn ngữ đời thường
Hãy tưởng tượng bạn là **nhà phát hành phim hoặc nền tảng chiếu phim**. Trước khi một bộ phim mới ra rạp (chưa ai xem, chưa có điểm IMDb), bạn có thông tin cơ bản: *đạo diễn là ai, 3 diễn viên chính là ai, thể loại gì, ngân sách bao nhiêu, dài mấy phút, nội dung tóm tắt ra sao*.

Hệ thống của chúng ta trả lời câu hỏi:
> **"Với những thông tin biết được TRƯỚC ngày công chiếu `t₀`, bộ phim mới này nhiều khả năng đạt khoảng mấy điểm IMDb (ví dụ `6.8 ± 0.7`), và yếu tố nào kéo điểm lên/xuống?"**

**Điểm khác biệt của một hệ thống ML thực chiến (2026–2027) so với cách làm notebook offline thông thường:**
- Một bài tập notebook offline chỉ đọc file tĩnh có sẵn, chạy vài dòng model rồi để đó — thậm chí dễ mắc sai lầm nghiêm trọng là dùng doanh thu hay số lượt vote (những thứ **chỉ có SAU khi phim đã chiếu**) để "đoán" điểm (gọi là **Data Leakage**).
- Dự án của nhóm được thiết kế từ đầu như một **hệ thống sản phẩm chạy thật (End-to-End ML System)**: người dùng nhập 1 bộ phim mới ngoài thực tế $\rightarrow$ hệ thống tự đi lấy dữ liệu hợp pháp tại thời điểm `t₀` $\rightarrow$ biến đổi thành đặc trưng $\rightarrow$ dự đoán kèm khoảng tin cậy và giải thích SHAP $\rightarrow$ lưu lại lịch sử vào DB để sau vài tuần đối chiếu với điểm IMDb thật.

### 2. Ẩn dụ "Nhà máy dự đoán điểm phim" (5 thành viên = 5 phân xưởng)

```mermaid
flowchart LR
  TV1["TV1: Kho & Nhập nguyên liệu<br/>(Data Engineering)"]
  TV2["TV2: Sơ chế & Đóng gói<br/>(Data Prep & Features)"]
  TV3["TV3: Phân tích & Dạy AI<br/>(EDA & Modeling)"]
  TV4["TV4: Kiểm định & Giải thích<br/>(Eval, XAI & MLOps)"]
  TV5["TV5: Cửa hàng & Quầy phục vụ<br/>(API, Web UI & Docker)"]

  TV1 -->|"Raw DB / Parquet<br/>+ fetch_movie_ondemand()"| TV2
  TV2 -->|"Feature Table as-of t0<br/>+ FeatureTransformer"| TV3
  TV3 -->|"Trained Model Artifact<br/>+ Metrics"| TV4
  TV4 -->|"Production Model (MLflow)<br/>+ SHAP + Conformal"| TV5
  TV1 -.->|"On-demand raw data"| TV5
  TV2 -.->|"Transform 1 phim mới"| TV5
```

1. **TV1 (Kho & Nhập nguyên liệu):** Đi lấy nguyên liệu thô hợp pháp từ IMDb TSV, Wikidata, Wikipedia API (bản lịch sử đúng ngày `t₀`), cất gọn vào kho (DuckDB/PostgreSQL + Parquet), đồng thời làm một "ống hút nhanh" để khi khách hỏi 1 phim mới thì đi lấy ngay trong vài giây.
2. **TV2 (Sơ chế & Đóng gói):** Ghép thông tin từ các nguồn khác nhau về đúng 1 bộ phim (`tconst`), đổi tiền tệ về USD, tính lịch sử điểm của đạo diễn/diễn viên *trước ngày phim chiếu*, đảm bảo tuyệt đối không lọt thông tin tương lai.
3. **TV3 (Phân tích & Dạy AI):** Khám phá toàn bộ bức tranh dữ liệu phim 2015–2025, chia dữ liệu chuẩn theo thời gian, rồi dạy các mô hình Machine Learning (Random Forest, LightGBM, CatBoost, XGBoost) học quy luật dự đoán điểm.
4. **TV4 (Kiểm định & Giải thích):** Chấm điểm mô hình công tâm theo thời gian, gắn công cụ giải thích **SHAP** (*vì sao 6.8 điểm?*), gắn **Conformal Prediction** (*sai số ± bao nhiêu?*), quản lý phiên bản bằng MLflow, và theo dõi dự đoán phim mới ngoài đời thật.
5. **TV5 (Cửa hàng & Quầy phục vụ):** Làm Backend API (`POST /predict`) và Giao diện Web (Streamlit) để người dùng gõ tên/mã phim mới vào là thấy ngay điểm dự đoán, khoảng tin cậy và lý do, đóng gói tất cả vào Docker.

### 3. Từ điển thuật ngữ Data Science cho người mới (Zero-to-One)

| Thuật ngữ | Giải thích đơn giản | Ví dụ trong dự án của nhóm |
| :--- | :--- | :--- |
| **Label (`y`)** | Đáp án mà mô hình cần học để đoán. | Điểm `averageRating` trên IMDb (từ 1.0 đến 10.0). |
| **Feature (`X`)** | Các thông tin đầu vào dùng để đoán `y`. | Ngân sách (`budget`), thời lượng (`runtime`), thể loại (`genres`), điểm lịch sử của đạo diễn. |
| **Data Leakage (Rò rỉ dữ liệu)** | Vô tình cho mô hình xem đáp án hoặc thông tin chỉ tồn tại *sau* thời điểm dự đoán. | Dùng `num_votes`, `worldwide_gross`, hay `awards` để đoán phim trước khi ra rạp. |
| **Mốc `t₀` & `as-of t₀`** | Thời điểm dự đoán (ví dụ ngày ra rạp). `as-of t₀` nghĩa là chỉ lấy dữ liệu tồn tại **trước hoặc bằng `t₀`**. | Lấy trang Wikipedia bản lưu *trước ngày chiếu*; tính điểm trung bình của đạo diễn chỉ từ các phim *đã chiếu trước đó*. |
| **Temporal Split** | Chia tập Học (Train) / Kiểm tra (Val/Test) **theo thời gian** thay vì bốc ngẫu nhiên. | Train: phim `<= 2023`; Val: `2024`; Test: `2025`; Live: `2026+`. |
| **Entity Resolution** | Ghép bản ghi của cùng một đối tượng từ nhiều nguồn khác nhau. | Ghép dòng phim trên IMDb (`tt0499549`) với trang Wikidata qua thuộc tính `P345`. |
| **Parquet & DuckDB** | Parquet là file lưu dữ liệu dạng cột cực nhanh và nhẹ; DuckDB là hệ CSDL phân tích chạy trực tiếp từ file, không cần cài server phức tạp. | Lưu dữ liệu thô ở `data/raw/*.parquet` và truy vấn bằng DuckDB / PostgreSQL. |
| **Baseline** | Mô hình/quy tắc đơn giản nhất làm "mức sàn" để đo xem AI xịn hơn được bao nhiêu. | Đoán mọi phim bằng điểm trung bình của thể loại đó, hoặc Random Forest cơ bản. |
| **MAE / RMSE** | Sai số trung bình (càng nhỏ càng tốt). `MAE = 0.6` nghĩa là dự đoán lệch trung bình `0.6` điểm IMDb. | Nếu phim thật 7.0 điểm, model MAE 0.6 thường đoán quanh 6.4 – 7.6. |
| **SHAP** | Thuật toán chỉ ra từng feature đã cộng thêm hay trừ bớt bao nhiêu điểm vào kết quả cuối. | Base 6.2 + Đạo diễn giỏi (+0.5) + Budget thấp (-0.1) = 6.6. |
| **Conformal Prediction** | Kỹ thuật bọc quanh mô hình để xuất ra **khoảng tin cậy** có bảo chứng xác suất (ví dụ 80% phim thật rơi vào khoảng này). | Trả về `[6.1, 7.5]` thay vì chỉ trả một con số `6.8`. |
| **MLflow** | Sổ nhật ký + kho lưu trữ model: ghi lại lần chạy nào dùng tham số gì, sai số bao nhiêu, file model nằm đâu. | TV3 log các thử nghiệm lên MLflow; TV4 gắn nhãn `Production`; TV5 load từ đó. |
| **REST API** | Cổng giao tiếp chuẩn qua HTTP (gửi JSON vào, nhận JSON ra) để Web UI gọi tới model Python. | `POST /predict` nhận `{"imdb_id": "tt..."}` trả về JSON điểm + giải thích. |
| **TDD (Test-Driven Dev)** | Viết bài kiểm tra tự động (unit test) trước/song song khi viết code để đảm bảo code chạy đúng và không hỏng khi người khác sửa. | `uv run pytest tests/ml_invariants/test_anti_leakage.py` kiểm tra tự động không có Data Leakage. |

---

## Phần B — Cơ chế Pre-Wave-0: Tự làm ngay TRƯỚC buổi họp chốt Wave 0

### 1. Nguyên tắc "Default Draft Contracts v0.1 + Config-driven"
Nhiều bạn lo ngại: *"Chưa họp Wave 0 để chốt DuckDB hay PostgreSQL, T-7 hay ngày chiếu, có dùng TMDB API hay không... thì làm sao dám code?"*
Giải pháp chuẩn công nghiệp đã được cài đặt sẵn trong [src/movierating/config.py](../../src/movierating/config.py) và [src/movierating/schemas.py](../../src/movierating/schemas.py):
- Nhóm thống nhất dùng **cấu hình mặc định v0.1** dưới đây để làm ngay hôm nay.
- Khi họp Wave 0, nếu chốt giữ nguyên $\rightarrow$ **0 phút sửa code**. Nếu đổi (ví dụ đổi `t₀` từ `0` sang `-7`, hoặc đổi `DATABASE_URL` từ DuckDB sang PostgreSQL) $\rightarrow$ **chỉ sửa 1 dòng config**, toàn bộ logic code Wave 1 vẫn dùng lại 100%.

### 2. Bộ 5 Draft Contracts v0.1 (Đã code sẵn trong `config.py` & `schemas.py`)

#### Contract 1 — Mốc thời gian `t₀` mặc định
- `PREDICTION_OFFSET_DAYS = 0` (mặc định dự đoán tại đúng `release_date`).
- Mọi hàm lấy dữ liệu lịch sử đều nhận tham số `as_of_date: date`.

#### Contract 2 — Storage mặc định
- Mặc định cục bộ: **DuckDB** (`data/movierating.duckdb`) + Raw **Parquet** (`data/raw/*.parquet`).
- Truy cập qua `DATABASE_URL` trong `.env` / `config.py` để sẵn sàng chuyển sang PostgreSQL khi chạy Docker Compose.

#### Contract 3 — Raw & Bronze Data Contract (Ranh giới TV1 $\rightarrow$ TV2)
7 bảng lõi được khai báo sẵn SQL trong [src/movierating/storage/db.py](../../src/movierating/storage/db.py) (cập nhật theo [ADR-0001](../adr/0001-multi-source-ingestion-and-resolution.md)):

| Bảng | Cột bắt buộc (tối thiểu) | Ghi chú |
| :--- | :--- | :--- |
| `movies_raw` | `tconst` (str PK), `primary_title` (str), `original_title` (str), `start_year` (int), `runtime_minutes` (int\|null), `genres` (str) | Nguồn: IMDb `title.basics` |
| `people_raw` | `nconst` (str PK), `primary_name` (str), `birth_year` (int\|null), `primary_profession` (str) | Nguồn: IMDb `name.basics` |
| `credits_raw` | `tconst` (str), `nconst` (str), `ordering` (int), `category` (str: director/actor/actress/writer) | Nguồn: IMDb `title.principals` |
| `rating_snapshots` | `tconst` (str), `snapshot_date` (date), `average_rating` (float), `num_votes` (int) | Nguồn: IMDb `title.ratings` |
| `wiki_revisions` | `tconst` (str PK), `wikidata_id` (str\|null), `enwiki_title` (str\|null), `as_of_date` (date), `rev_id` (int\|null), `budget_raw` (str\|null), `budget_amount` (float\|null), `budget_currency` (str\|null), `countries` (str), `production_companies` (str), `plot_summary` (str\|null), `infobox_json` (str/json), `field_provenance` (json) | Bảng Silver tổng hợp `as-of t₀` từ Wikidata + MediaWiki |
| `source_enrichment_raw` | `source_name` (str), `source_record_id` (str), `tconst_hint` (str\|null), `title` (str\|null), `release_year` (int\|null), `as_of_date` (date), `supports_as_of` (bool), `payload_json` (str/json), `fetched_at` (timestamp) — PK `(source_name, source_record_id, as_of_date)` | **Bảng Bronze đa nguồn (ADR-0001):** lưu nguồn mới (`imdb_akas`, `wikidata_extended`, `tmdb`, ...) với checkpoint riêng từng nguồn & cờ chống leakage `supports_as_of` |
| `predictions` | `prediction_id` (str PK), `tconst` (str\|null), `query_title` (str), `model_version` (str), `predicted_at` (datetime), `as_of_date` (date), `y_hat` (float), `ci_lower` (float), `ci_upper` (float), `explanation_json` (str/json) | Dùng cho TV4 & TV5 |

#### Contract 4 — Feature Table Contract (Ranh giới TV2 $\rightarrow$ TV3 & TV4)
- **Định danh & Split:** `tconst` (unique), `release_year` (int), `split` (`train` | `val` | `test` | `prospective`), `target_rating` (`y`, float — lấy từ `rating_snapshots` mới nhất), `eval_num_votes` (metadata chỉ dùng cho slice evaluation/sample_weight của TV3/TV4, **tuyệt đối không** đưa vào vector `X`).
- **66 Features lõi hợp lệ (`as-of t₀`):** `runtime_minutes`, `release_month`, `budget_usd` (float\|null), `log_budget_usd`, `is_budget_missing` (0/1), `genre_*` (multi-hot), `country_*`, `num_production_companies`, `director_prev_movies_count`, `director_prev_avg_rating`, `is_debut_director`, `cast_top3_prev_avg_rating`, `cast_top3_prev_movies_sum`, `plot_char_len`, `has_plot_summary`, `plot_emb_0..15`.
- **FeatureBlock Plugins (ADR-0001 — gắn qua `FeatureTransformer(extra_blocks=[...])`):**
  - `WikidataExtendedFeatureBlock` (nguồn `wikidata_extended`, `supports_as_of=True`): mặc định `include_distributor_features=False` xuất **19 cột sạch** (`wd_release_month/sin/cos` từ `MIN(P577)` sửa bug `release_month=12`, `wd_is_franchise`, 10 cột `wd_lang_*`, `wd_ext_budget_*`, `wd_ext_num_companies`, `is_wd_ext_missing`).
  - `ImdbAkasFeatureBlock` (nguồn `imdb_akas`, `supports_as_of=False`): mặc định `include_count_features=False` chỉ xuất **7 cột sạch geo/festival** (`akas_has_us/gb/jp/in/fr`, `akas_has_festival`, `is_akas_missing`), khóa các cột đếm proxy `num_votes`.
- **DANH SÁCH CỘT CẤM (`FORBIDDEN_LEAKAGE_COLUMNS` trong `config.py`):** `num_votes`, `numVotes`, `average_rating`, `averageRating`, `target_rating`, `worldwide_gross`, `domestic_gross`, `awards`, `num_user_reviews`, `num_critic_reviews`.

#### Contract 5 — Prediction API Contract (Ranh giới TV1/2/4 $\leftrightarrow$ TV5)
`POST /predict` (đã định nghĩa trong `PredictRequest` và `PredictResponse` ở `schemas.py`):
- **Request JSON:**
```json
{
  "imdb_id": "tt15398776",
  "title": "Oppenheimer",
  "release_year": 2023
}
```
*(Bắt buộc có `imdb_id` HOẶC `title`.)*
- **Response JSON (`200 OK`):**
```json
{
  "imdb_id": "tt15398776",
  "title": "Oppenheimer",
  "as_of_date": "2023-07-21",
  "predicted_rating": 8.12,
  "confidence_interval": { "lower": 7.42, "upper": 8.82, "coverage": 0.80 },
  "top_factors": [
    { "feature": "director_prev_avg_rating", "value": 8.15, "shap_impact": 0.48 },
    { "feature": "budget_usd", "value": 100000000, "shap_impact": 0.22 },
    { "feature": "runtime_minutes", "value": 180, "shap_impact": 0.14 }
  ],
  "model_version": "lgbm-v1.0.0",
  "data_source": "ondemand_wikidata_imdb",
  "warnings": []
}
```

### 3. Quyết định Wave 0 đã chốt & Lộ trình linh hoạt

Nhóm đã chốt giữ bộ **Mặc định v0.1** làm cấu hình chính thức để toàn bộ 5 thành viên triển khai song song ngay lập tức mà không cần sửa code/test nền tảng (`test_contracts.py` và `test_api.py` giữ nguyên trạng thái xanh):

| # | Quyết định | Chốt chính thức (Wave 0) | Cơ chế linh hoạt ở Wave 2 / Wave 3 (không phá vỡ Contract) |
| :--- | :--- | :--- | :--- |
| 1 | Mốc dự đoán `t₀` | **Giữ Default `PREDICTION_OFFSET_DAYS = 0`** (đúng ngày công chiếu) | Toàn bộ hàm nhận `as_of_date` động; ở **Wave 3 (Prospective Eval)**, TV4/TV5 vẫn test được các phim sắp chiếu (`T-7`) mà không phải crawl lại dữ liệu cũ 2015–2025. |
| 2 | Database chính | **DuckDB + Parquet** (local dev), **PostgreSQL** (Docker Wave 3) | Đổi biến `DATABASE_URL` trong `.env` / `docker-compose.yml`. |
| 3 | Có dùng TMDB API? | **Chưa bắt buộc ở Wave 1** (chỉ IMDb TSV + Wikidata/Wikipedia `as-of t₀`) | Nếu `acquisition_stats.json` (TV1) cho thấy tỷ lệ có `budget` quá thấp (`< 20%`) hoặc phim mới 2026 hay miss, TV1 mở rộng connector TMDB làm **fallback** ở cuối Wave 2 / Wave 3 qua `TMDB_API_KEY` trong `.env`. |
| 4 | Ngưỡng lọc `numVotes` | **Giữ Default `MIN_NUM_VOTES = 100`** | TV3 chứng minh bằng biểu đồ EDA (`< 100` vs `>= 100`) & thử nghiệm độ nhạy (`sample_weight`); TV4 đánh giá tách riêng slice `100–999` vs `>= 1000` votes. |
| 5 | Giao diện Web UI | **Streamlit** (MVP 3 tab) | Nếu đổi frontend, chỉ TV5 đổi thư mục `ui/`, giữ nguyên Prediction API Contract. |

---

## Phần C — Hướng dẫn Setup máy từ con số 0 (Chung cho cả 5 người)

### Bước 1: Cài công cụ bắt buộc (trên Windows / macOS / Linux)
1. **Git:** Tải từ `git-scm.com`.
2. **Python 3.12+:** Tải từ `python.org` (Windows nhớ tick *Add Python to PATH*).
3. **`uv` (trình quản lý gói Python cực nhanh thay cho `pip`):**
   - Windows PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
4. **VS Code:** Cài extension *Python* và *Ruff*.

### Bước 2: Clone repo & Tạo nhánh làm việc riêng
> **Quy tắc vàng:** Không bao giờ code trực tiếp lên nhánh `main`. Mỗi thành viên làm trên nhánh riêng theo tên `feat/tv<số>-<tên-ngắn>`.

```bash
git clone <url-repo-nhom>
cd movie-rating-system
cp .env.example .env
git checkout -b feat/tv1-data-engineering   # Đổi tv1 thành tv2, tv3, tv4, tv5 tương ứng
```

### Bước 3: Kiểm tra cấu trúc repo & chạy thử ngay Day 0
Khung dự án đã được khởi tạo sẵn toàn bộ module và test stubs tại `src/movierating/`, `ui/` và `tests/`:

```bash
uv sync                            # Cài toàn bộ dependencies từ pyproject.toml
uv run ruff check .                # Kiểm tra lỗi format/syntax code
uv run pytest -v                   # Chạy test (test_contracts & test_api xanh ngay từ Day 0!)
```

Khi bắt đầu thực hiện phần của mình theo chu trình **3-Tier Pipeline Gate TDD (Red $\rightarrow$ Green $\rightarrow$ Refactor)**:
- Bộ test được tổ chức thành 3 tầng tương ứng CI ([.github/workflows/ci.yml](../../.github/workflows/ci.yml)):
  1. `tests/unit/` — Unit tests cho từng module & plugin.
  2. `tests/contracts/` — Hợp đồng biên (`config`/`schemas`, DB 7 bảng, `feature_table`, API).
  3. `tests/ml_invariants/` — Anti-leakage, Train-Serving Skew, Dirty-data resilience, Determinism/Idempotency, Behavioral smoke.
- Các module TV3/TV4 chưa cài đặt dùng `@pytest.mark.xfail(strict=True, raises=NotImplementedError)` (tuyệt đối **không** dùng `@pytest.mark.skip`). Khi triển khai xong một hàm, gỡ `xfail` và đảm bảo toàn bộ 3 tầng xanh:
  ```bash
  uv run ruff check .
  uv run ruff format --check src/movierating/preparation/ tests/ scripts/
  uv run pytest tests/ -v
  ```

---

## Phần D — WBS Tổng Thể & Ma trận Vai trò, Trách nhiệm, Handoff

### 1. Work Breakdown Structure (WBS) theo Wave & Trạng thái hiện tại

| Mã WBS | Gói công việc | Chủ trì | Trạng thái | Đầu ra / Mốc kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| **W0** | Chốt Contracts v0.1 (`t₀=0`, `MIN_NUM_VOTES=100`, DuckDB/Parquet, API Contract) | Cả 5 TV | **Hoàn thành** | `config.py`, `schemas.py`, `tests/contracts/` xanh |
| **W1.1** | Ingestion IMDb TSV + Wikidata `P345` + Wikipedia `as-of t₀` + `fetch_movie_ondemand()` | TV1 | **Hoàn thành** | DB `54.456` phim hợp lệ, `acquisition_stats.json` |
| **W1.2** | Refactor TV1 SOLID (`pipeline.py`, `SourceRegistry`) + **ADR-0001 Bronze `source_enrichment_raw`** | TV1 (+ TV2) | **Hoàn thành** | [ADR-0001](../adr/0001-multi-source-ingestion-and-resolution.md), `tests/contracts/test_db_contract.py` |
| **W2.1** | TV2 Cleaners, Multi-source Resolution (`reconcile_sources`), Cast/Crew History `as-of t₀`, vectorized `FeatureTransformer` (`fit`/`transform`) | TV2 | **Hoàn thành** | `feature_table.parquet` (`54.456` dòng), `data_funnel.json`, `refactor_after_scorecard.json` (skew `6.94e-17`) |
| **W2.2** | Mở rộng nguồn #4 (`imdb_akas` clean geo/festival) & nguồn #5 (`wikidata_extended` `P577`/`P179`/`P364`/`P2130`, `12.523` phim gồm 100% `Val 2024`) + Ablation `Val 2024` | TV1 + TV2 | **Hoàn thành (12.5k; 100% Val 2024)** | `ablation_imdb_akas_val2024.json`, `ablation_wikidata_extended_val2024.json` (`-1.55%` MAE matched, `-8.2%` nhóm có budget) |
| **W2.3** | Backfill nốt `41.933` phim `wikidata_extended` & rebuild `feature_table.parquet` phủ 100% (`92` cột sạch, `0` C901) | TV1 + TV2 | **Hoàn thành (100% 54.456 phim)** | `wikidata_extended_stats.json` (`stored_total = 54456`, `http_errors = 0`), `ablation_wikidata_extended_val2024.json` (`Val 2024 MAE = 0.7819`) |
| **W2.4** | EDA 2015–2025, Baselines, LightGBM/CatBoost/XGBoost, Ablation & Optuna trên `Val 2024` | TV3 | **Sẵn sàng triển khai** | `eda_*.png`, `model_comparison.csv`, `ablation_study.csv`, `models/best_model.joblib` |
| **W2.5** | MLflow Registry + Model Gate, SHAP, Conformal 80%, Error Analysis trên `Test 2025` | TV4 | **Sẵn sàng triển khai** | Model `Production` trên MLflow, `shap_summary.png`, top-20 error analysis |
| **W3.1** | Tích hợp `RealPredictionService` (tối ưu index `people_history` `< 60ms`), 3 tab UI, Docker Compose & CI | TV5 | **Chờ W2.4–W2.5** | `docker compose up` chạy sạch End-to-End |
| **W3.2** | `snapshot_job.py` cập nhật `rating_snapshots`, Prospective Live Eval 2026+ & Data Drift | TV1 + TV4 | **Chờ W3.1** | Bảng Predicted vs. Actual 10–20 phim mới 2026+ |

### 2. Bảng Ma trận Vai trò, File sở hữu & Handoff

| Thành viên | Playbook chi tiết | File Code chính (`src/movierating/...`) | Bộ Test 3 tầng (`tests/...`) | Bàn giao cho ai? |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** | [TV1_data_engineering.md](./TV1_data_engineering.md) | `ingestion/` (`imdb_tsv`, `wikidata`, `wikidata_extended`, `wikipedia`, `imdb_akas`, `pipeline`, `batch_runner`, `ondemand`, `snapshot_job`), `storage/db.py`, `config.py` | `tests/unit/test_ingestion_connectors.py`, `test_imdb_akas_extension.py`, `test_wikidata_extended.py`, `tests/contracts/test_db_contract.py` | DB 7 bảng + `sample_1000.parquet` $\rightarrow$ TV2; `fetch_movie_ondemand()` $\rightarrow$ TV5 |
| **TV2** | [TV2_data_prep_features.md](./TV2_data_prep_features.md) | `preparation/` (`matching`, `cleaners`, `history_features`, `cohort`, `text_features`, `transformer`, `akas_features`, `wikidata_extended_features`) | `tests/unit/test_cleaners.py`, `test_matching_logic.py`, `test_history_and_cohort.py`, `tests/contracts/test_feature_table_contract.py`, `tests/ml_invariants/*` | `feature_table.parquet` + `FeatureBlock` plugins $\rightarrow$ TV3, TV4; `FeatureTransformer` $\rightarrow$ TV5 |
| **TV3** | [TV3_eda_modeling.md](./TV3_eda_modeling.md) | `modeling/` (`eda.py`, `baselines.py`, `train.py`, `ablation.py`, `tune.py`) | `tests/ml_invariants/test_behavioral_smoke.py` + unit tests mới trong `tests/unit/` | Model artifact + experiment runs $\rightarrow$ TV4 |
| **TV4** | [TV4_eval_xai_mlops.md](./TV4_eval_xai_mlops.md) | `evaluation/` (`registry.py`, `metrics.py`, `conformal.py`, `xai.py`, `error_analysis.py`, `prospective.py`, `drift.py`) | `tests/unit/test_metrics_and_gate.py`, `tests/ml_invariants/test_behavioral_smoke.py` | Model `Production` (MLflow) + `explain_single()` $\rightarrow$ TV5 |
| **TV5** | [TV5_api_ui_integration.md](./TV5_api_ui_integration.md) | `serving/api.py`, `serving/service.py`, `ui/app.py`, `Dockerfile` | `tests/contracts/test_api_contracts.py` | Hệ thống chạy End-to-End $\rightarrow$ Hội đồng & Nhóm |
