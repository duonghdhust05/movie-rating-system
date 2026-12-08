# Playbook TV1 — Data Engineering (Acquisition & Storage)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả yêu cầu:** [SRS.md §4.1 & §5](../SRS.md)
> **Nhánh Git gợi ý:** `feat/tv1-data-engineering`
> **Thư mục sở hữu:** [src/movierating/storage/](../../src/movierating/storage/) & [src/movierating/ingestion/](../../src/movierating/ingestion/)
>
> **Cập nhật phạm vi chính thức (2026-12-08 — Kế hoạch 1-Config IMDb):**
> TV1 tập trung hoàn toàn vào pipeline IMDb chính chủ (`imdb_tsv.py`, `snapshot_job.py`, `ondemand.py` tra cứu DuckDB) cung cấp đúng 16 trường chuẩn trong `data/sample/TV1_TV2_IMDB_FIELDS.md` (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`). Các connector đa nguồn cũ (`wikidata*`, `wikipedia`, `tmdb`, `imdb_akas`, `batch_runner`, `pipeline`) đã được lưu trữ tại `expired/src/movierating/ingestion/`.

---

## 1. High-Level — Vai trò & Tầm quan trọng của bạn

Bạn là **người mở khóa đầu tiên của toàn dự án**. Nếu TV1 thu thập dữ liệu sạch, đúng chuẩn pháp lý và có lịch sử theo thời gian, 4 thành viên còn lại mới có nguyên liệu chuẩn để chạy.

- **Bạn nhận từ ai:** Không phụ thuộc code của ai. Bạn chỉ cần tuân thủ **Raw Data Contract** trong [src/movierating/config.py](../../src/movierating/config.py) và [src/movierating/schemas.py](../../src/movierating/schemas.py).
- **Bạn giao cho ai:**
  1. Giao **DuckDB/PostgreSQL + file `data/sample/sample_1000.parquet`** cho **TV2** (ngay trong Wave 1) để TV2 làm sạch và tạo feature.
  2. Giao hàm **`fetch_movie_ondemand(imdb_id_or_title)`** cho **TV5** (ở Wave 2) để khi người dùng gõ một bộ phim mới lên Web, hệ thống tự đi lấy dữ liệu trực tiếp trong `< 15 giây`.
  3. Giao bảng **`rating_snapshots`** cập nhật tự động cho **TV4** để theo dõi điểm thật của các phim mới sau 1–3 tuần.
- **Nếu bạn làm sai, dự án gãy ở đâu?**
  - Nếu bạn cố scrape HTML IMDb: vi phạm điều khoản sử dụng, dễ bị WAF chặn 403/Captcha liên tục khi demo live.
  - Nếu bạn lưu JSON/CSV rời rạc không có bảng `rating_snapshots`: hệ thống sẽ không có dữ liệu lịch sử để đối chiếu dự đoán với thực tế.
  - Nếu bạn lấy trang Wikipedia bản *hiện tại* mà không lấy bản *tại ngày phát hành `t₀`*: TV2 và TV3 sẽ dính Data Leakage (dùng thông tin tương lai để đoán quá khứ).

---

## 2. Kiến thức chuyên môn cốt lõi (Zero-to-One)

1. **IMDb Non-Commercial Datasets (TSV):** Thay vì cào web HTML, IMDb cho tải miễn phí 7 file nén `.tsv.gz` mỗi ngày tại `https://datasets.imdbws.com/`. File TSV giống CSV nhưng các cột ngăn cách bởi phím `Tab (\t)`, ký tự `\N` nghĩa là giá trị bị thiếu (`Null`).
2. **SPARQL & Wikidata (`P345`):** Wikipedia là bài viết văn bản khó đọc bằng máy, còn **Wikidata** là cơ sở dữ liệu có cấu trúc đứng sau Wikipedia. Mỗi phim có các mã thuộc tính cố định: `P345` = IMDb ID (`tt...`), `P2130` = Budget, `P495` = Quốc gia, `P272` = Hãng sản xuất. Bạn gửi 1 câu hỏi ngôn ngữ **SPARQL** tới `https://query.wikidata.org/sparql` và nhận về JSON sạch.
3. **MediaWiki Revisions API (Lấy dữ liệu đúng thời điểm `t₀`):** Mọi trang Wikipedia đều lưu lại toàn bộ lịch sử chỉnh sửa. Khi truyền `rvstart=<ngay_phat_hanh>` vào API của Wikipedia, bạn nhận về **đúng nội dung bài viết tại ngày phim ra rạp**, loại bỏ các chỉnh sửa xảy ra sau khi phim nổi tiếng hay đoạt giải.
4. **Rate-limit, Retry & User-Agent:** Khi gọi API công cộng của Wikimedia, bạn bắt buộc phải khai báo danh tính qua header `User-Agent` (nếu không sẽ bị lỗi `403`), phải nghỉ giữa các lần gọi (`1.5 giây/batch`), và phải tự thử lại có giãn cách thời gian (*exponential backoff*) nếu mạng chập chờn hoặc gặp HTTP `429 Too Many Requests`.
5. **Batch vs. On-demand Ingestion:**
   - *Batch:* chạy 1 lần cho hàng trăm nghìn phim cũ (cần checkpoint/resume để lỡ rớt mạng không phải chạy lại từ đầu).
   - *On-demand:* chỉ tìm đúng 1 phim mà người dùng vừa nhập trên Web UI (ưu tiên tốc độ `< 15 giây`).

---

## 3. Bắt đầu ngay TRƯỚC buổi họp Wave 0 (Pre-Wave-0 Self-Start)

Khung `config.py`, `schemas.py` và `storage/db.py` đã tạo sẵn trong repo. Bạn có thể làm **5 việc này ngay hôm nay** mà không cần chờ họp chốt Wave 0:

1. **Kiểm tra `src/movierating/config.py` và `src/movierating/schemas.py`:** Chạy `uv run pytest tests/contracts/test_config_and_schemas.py -v` để hiểu cấu trúc `Settings`, `WikiMovieRecord` và `SourceEnrichmentRecord`.
2. **Hoàn thiện `init_db()` và `get_connection()` trong [src/movierating/storage/db.py](../../src/movierating/storage/db.py):** Dùng `duckdb.connect(...)` thực thi `SCHEMA_SQL_STATEMENTS` đã viết sẵn.
3. **Viết script tải thử 4 file IMDb TSV** (`title.basics.tsv.gz`, `title.ratings.tsv.gz`, `title.principals.tsv.gz`, `name.basics.tsv.gz`) trong `imdb_tsv.py`, lọc `titleType == 'movie'` và `startYear >= 2015`, xuất sẵn `data/sample/sample_1000.parquet` cho TV2 & TV3.
4. **Chạy thử câu query SPARQL trên trình duyệt** tại `https://query.wikidata.org` với 2 mã phim `tt0499549` (Avatar) và `tt15398776` (Oppenheimer) để thấy cấu trúc JSON trả về.
5. **Mở [tests/unit/test_ingestion_connectors.py](../../tests/unit/test_ingestion_connectors.py)** và chạy `uv run pytest tests/unit/test_ingestion_connectors.py tests/contracts/test_db_contract.py -v` theo chuẩn 3-Tier Pipeline Gate.

---

## 4. Low-Level Step-by-Step Guide (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Wave 3)

### Wave 1 — Kho dữ liệu IMDb TSV & Prototype Wikidata Crawler

- **Bước 1.1: Cài đặt DB Connection & Schema ([src/movierating/storage/db.py](../../src/movierating/storage/db.py))**
  - Hoàn thiện `get_connection(db_url)` (tách đường dẫn từ `duckdb:///...` khi dùng DuckDB) và `init_db(db_url)` chạy lần lượt `SCHEMA_SQL_STATEMENTS` để tạo 6 bảng: `movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `wiki_revisions`, `predictions`.

- **Bước 1.2: Viết bộ nạp IMDb TSV ([src/movierating/ingestion/imdb_tsv.py](../../src/movierating/ingestion/imdb_tsv.py))**
  - `download_imdb_tsv(target_dir: Path)`: tải 4 file `.tsv.gz` từ `https://datasets.imdbws.com/` bằng `httpx` streaming (không load cả file vào RAM).
  - `ingest_imdb_to_db(raw_dir: Path, db_conn, min_year: int = 2015, export_sample: int | None = 1000)`:
    - Dùng `duckdb` đọc trực tiếp `.tsv.gz` (nhớ xử lý `nullstr='\N'`): lọc `titleType = 'movie'`, `isAdult = 0`, `startYear >= 2015`.
    - Nạp vào `movies_raw`, `people_raw`, `credits_raw` (chỉ giữ `director`, `actor`, `actress`, `writer`).
    - Ghi thêm 1 dòng `snapshot_date = date.today()` vào `rating_snapshots` (không ghi đè ngày cũ).
  - Chạy CLI: `uv run python -m movierating.ingestion.imdb_tsv --min-year 2015 --export-sample 1000`.
  - **Cách kiểm tra log đúng:** Log in ra số dòng `movies_raw` (~200k+), số dòng `rating_snapshots`, và tạo ra file `data/sample/sample_1000.parquet`.

- **Bước 1.3: Viết Wikidata Batch Crawler ([src/movierating/ingestion/wikidata.py](../../src/movierating/ingestion/wikidata.py))**
  - `build_sparql_query(tconst_list)`: nhúng `VALUES ?imdb_id { "tt..." ... }` lấy `?imdb_id`, `?film`, `?budget`, `?budgetUnitLabel`, `?countryLabel`, `?companyLabel`, `?enwiki_url`.
  - `fetch_wikidata_batch(tconst_list, client, sleep_seconds=1.5)`:
    - Bắt buộc set header `User-Agent` từ `settings.WIKIDATA_USER_AGENT` và `Accept: application/sparql-results+json`.
    - Bọc decorator `@retry` (`tenacity`): retry 4 lần với `wait_exponential(multiplier=2, min=2, max=30)` khi gặp `httpx.TimeoutException` hoặc HTTP `429, 502, 503, 504`.
    - Gom nhóm các dòng trả về theo `imdb_id` thành list `countries`, `production_companies`, validate qua `WikiMovieRecord`.
    - Ngủ `time.sleep(sleep_seconds)` giữa mỗi batch.
  - Chạy thử trên `sample_1000.parquet`: chia 20 batch $\times$ 50 phim, lưu vào bảng `wiki_revisions`.

### Wave 2 — Wikipedia Revision History (`as-of t₀`) & On-demand Fetcher

- **Bước 2.1: Lấy Wikipedia Infobox & Summary đúng thời điểm `t₀` ([src/movierating/ingestion/wikipedia.py](../../src/movierating/ingestion/wikipedia.py))**
  - Hoàn thiện `fetch_wiki_revision_asof(enwiki_title: str, as_of_date: date) -> dict`:
    - Gọi MediaWiki API `https://en.wikipedia.org/w/api.php` với params:
      `action=query`, `prop=revisions`, `titles=<enwiki_title>`, `rvlimit=1`, `rvprop=ids|timestamp|content`, `rvslots=main`, `rvdir=older`, `rvstart=<as_of_date>T23:59:59Z`, `format=json`.
    - Dùng `mwparserfromhell` tách template `Infobox film` (`budget`, `runtime`, `country`, `language`, `released`, `studio`) và tách đoạn mở đầu (*lead section*) làm `plot_summary`.
    - Nếu không có revision nào trước `as_of_date`, ghi `rev_id = None` và log cảnh báo `no_pre_release_revision`.

- **Bước 2.2: Chạy Full Batch có Checkpoint/Resume ([src/movierating/ingestion/batch_runner.py](../../src/movierating/ingestion/batch_runner.py))**
  - Trước khi chạy mỗi batch, query bảng `wiki_revisions` xem `tconst` nào **đã có rồi thì bỏ qua** (checkpoint/resume tự nhiên qua DB).
  - Xuất báo cáo thống kê `docs/reports/acquisition_stats.json`: tổng `tconst`, tỷ lệ tìm thấy trên Wikidata, tỷ lệ có `enwiki_title`, tỷ lệ có `rev_id` trước `t₀`, tỷ lệ có `budget`, tổng lỗi HTTP.

- **Bước 2.3: Đóng gói `fetch_movie_ondemand()` cho TV5 ([src/movierating/ingestion/ondemand.py](../../src/movierating/ingestion/ondemand.py))**
  - Hoàn thiện `fetch_movie_ondemand(imdb_id=None, title=None, release_year=None) -> dict`:
    1. Kiểm tra trong DB (`movies_raw` + `wiki_revisions`) xem đã có dữ liệu đủ chưa. Nếu có, trả về ngay (`< 0.1s`).
    2. Nếu chưa có `imdb_id` (user chỉ nhập `title`), gọi MediaWiki `opensearch` hoặc Wikidata search tìm `tconst` và `enwiki_title`. Nếu không tìm thấy $\rightarrow$ ném `MovieNotFoundError` (TV5 đã bắt lỗi này thành HTTP 404).
    3. Gọi `fetch_wikidata_batch([imdb_id])` + `fetch_wiki_revision_asof(...)` với `timeout=8s`.
    4. Lưu vào DB và trả về dict chuẩn **Raw Data Contract** cho TV2/TV5.

- **Bước 2.4: Mở rộng kiến trúc đa nguồn Bronze theo [ADR-0001](../adr/0001-multi-source-ingestion-and-resolution.md) *(Đã hoàn thành Wave 2)***
  - **Storage 7 bảng ([storage/db.py](../../src/movierating/storage/db.py)):** Bổ sung bảng Bronze **`source_enrichment_raw`** (`PK (source_name, source_record_id, as_of_date)`, cột `supports_as_of`, `payload_json`) + cột `field_provenance` trên `wiki_revisions` + checkpoint/resume riêng theo `source_name` (`list_pending_movies(source_name=...)`).
  - **SOLID Orchestration ([ingestion/pipeline.py](../../src/movierating/ingestion/pipeline.py)):** `SourceRegistry` + cách ly lỗi HTTP từng nguồn (*fault isolation*) để một nguồn timeout không làm gãy nguồn khác.
  - **Nguồn #4 — IMDb `title.akas.tsv.gz` ([ingestion/imdb_akas.py](../../src/movierating/ingestion/imdb_akas.py)):** Nạp Bronze với `supports_as_of = FALSE` (`235.958` dòng), dùng để trích tín hiệu khu vực/liên hoan phim sạch qua plugin TV2.
  - **Nguồn #5 — Wikidata Extended `as-of t₀` ([ingestion/wikidata_extended.py](../../src/movierating/ingestion/wikidata_extended.py)):** Truy vấn SPARQL gộp `GROUP BY ?imdb_id` lấy `MIN(?pubDate)` (`P577` sửa lỗi `release_month=12`), `P179` (franchise), `P364` (ngôn ngữ gốc), `P750` (nhà phát hành), `P2130/P495/P272` (`supports_as_of = TRUE`). Hỗ trợ lọc `--years`, `--max-year`, `--order {votes,random}` + `--seed`, và tự chia đôi batch khi timeout. Hiện đã crawl **`12.523` phim** (100% `Val 2024` + `7.431` Train, `http_errors = 0`); còn `41.933` phim backfill resumable (~1.6h).

### Wave 3 — Lập lịch tự động, Giám sát & Mở rộng linh hoạt (Đã chốt ở Wave 0)
- **Bước 3.1: Job cập nhật `rating_snapshots` ([src/movierating/ingestion/snapshot_job.py](../../src/movierating/ingestion/snapshot_job.py))**
  - Hoàn thiện `run_rating_snapshot_job(db_conn)` chạy định kỳ tải lại `title.ratings.tsv.gz` và nối thêm dòng mới vào `rating_snapshots` cho các phim có trong `predictions` (để TV4 đối chiếu điểm dự đoán với điểm thật).

- **Bước 3.2: Cơ chế linh hoạt theo quyết định Wave 0 (Không phá vỡ Raw Data Contract)**
  - **Hỗ trợ linh hoạt mốc `t₀` (`PREDICTION_OFFSET_DAYS = 0` mặc định, `T-7` cho Prospective Eval):** Luôn giữ `as_of_date: date` là tham số truyền vào trong `fetch_wiki_revision_asof()` và `fetch_movie_ondemand()`. Khi TV4/TV5 gọi dự đoán thử nghiệm phim sắp chiếu cuối 2026 (trước ngày công chiếu 7 ngày), hệ thống tự động lấy revision tính tới `as_of_date` đó mà không cần chỉnh lại batch dữ liệu cũ 2015–2025.
  - **Cơ chế TMDB Fallback (Kích hoạt có điều kiện ở cuối Wave 2 / Wave 3):** Wave 1 **chưa dùng TMDB API** để đảm bảo tốc độ và tính chuẩn mực `as-of t₀` của Wikipedia. Tuy nhiên, sau khi xuất `docs/reports/acquisition_stats.json`, nếu nhận thấy:
    1. Tỷ lệ có `budget` trên tập batch quá thấp (`< 20%`), **hoặc**
    2. `fetch_movie_ondemand()` thường xuyên không tìm thấy phim mới năm 2026 trên Wikidata/Wikipedia (`MovieNotFoundError`),
    TV1 có thể bổ sung module fallback tùy chọn tại [src/movierating/ingestion/tmdb.py](../../src/movierating/ingestion/tmdb.py) (bật bằng `ENABLE_TMDB_FALLBACK=true` và `TMDB_API_KEY` trong `.env`, tuyệt đối không commit key lên Git) chỉ để điền khuyết `budget` / `release_date` / thông tin phim mới 2026, và **vẫn chuẩn hóa đầu ra về đúng schema `WikiMovieRecord` / bảng `wiki_revisions`** (ưu tiên Wikidata/Wikipedia `as-of t₀` trước, TMDB chỉ làm nguồn dự phòng và ghi rõ vào `data_source="tmdb_fallback"`).

---

## 5. TDD Plan (3-Tier Pipeline Gate)

Chạy kiểm tra toàn bộ tầng Unit & Contract của TV1 (`uv run pytest tests/unit/test_ingestion_connectors.py tests/unit/test_imdb_akas_extension.py tests/unit/test_wikidata_extended.py tests/contracts/test_db_contract.py -v`):

| ID | File Test | Nội dung kiểm chứng |
| :--- | :--- | :--- |
| `T1.1` | [tests/contracts/test_config_and_schemas.py](../../tests/contracts/test_config_and_schemas.py) | `WikiMovieRecord` / `SourceEnrichmentRecord` chặn `tconst` sai, `budget < 0`, validate `supports_as_of`. |
| `T1.2` | [tests/unit/test_ingestion_connectors.py](../../tests/unit/test_ingestion_connectors.py) | Retry `429` + header `User-Agent`, MediaWiki `rvdir=older`/`rvstart`, resume skips, HTTP fault isolation. |
| `T1.3` | [tests/contracts/test_db_contract.py](../../tests/contracts/test_db_contract.py) | Schema 7 bảng (gồm Bronze `source_enrichment_raw`), per-source checkpoint & `field_provenance`. |
| `T1.4` | [tests/unit/test_imdb_akas_extension.py](../../tests/unit/test_imdb_akas_extension.py) & [test_wikidata_extended.py](../../tests/unit/test_wikidata_extended.py) | Bronze `imdb_akas` (`supports_as_of=False`), `wikidata_extended` (`MIN(P577)`, `--years`, `--order random`, resume idempotency). |

---

## 6. Expected Output & Definition of Done (DoD)

| Giai đoạn | Đầu ra cụ thể (Artifact / Bảng DB / Chỉ số) | Trạng thái | Người nghiệm thu |
| :--- | :--- | :--- | :--- |
| **Pre-Wave-0 / Wave 1** | DB 7 bảng chuẩn contract; >200k phim IMDb TSV (`54.456` cohort hợp lệ); `sample_1000.parquet` | **Hoàn thành** | TV2, TV3 |
| **Wave 2** | `wiki_revisions` (`6.007` phim `as-of t₀`), `fetch_movie_ondemand()`, SOLID `pipeline.py`, **ADR-0001 Bronze** (`imdb_akas` 235k + `wikidata_extended` 12.5k gồm 100% `Val 2024`) | **Hoàn thành** | TV2, TV5 |
| **Wave 2.5 (Next)** | Backfill nốt `41.933` phim `wikidata_extended` (`stored_total >= 54.456`, `http_errors = 0`) | **Kế hoạch ngày kế tiếp** | TV2, TV3 |
| **Wave 3** | `snapshot_job.py` chạy định kỳ cập nhật `rating_snapshots` cho phim mới 2026 | **Chưa bắt đầu** | TV4 |

---

## 7. Kịch bản bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm lại dùng Wikipedia/Wikidata thay vì crawl HTML trực tiếp từ IMDb?"*
   - **Trả lời:** Điều khoản IMDb cấm crawl HTML và chặn bot bằng AWS WAF; HTML cũng không ổn định và không có lịch sử chỉnh sửa. Nhóm dùng **IMDb Non-Commercial Datasets** hoàn toàn hợp pháp để lấy khung phim + rating, kết hợp **Wikidata/Wikipedia API** để bổ sung `budget`, `country`, `production_companies`, `plot`.
2. **Hội đồng hỏi:** *"Wikipedia bị người dùng sửa liên tục sau khi phim nổi tiếng, làm sao tránh dữ liệu bị lộ tương lai?"*
   - **Trả lời:** Khi gọi MediaWiki API, hệ thống truyền `rvdir=older` và `rvstart=<release_date>` để lấy **đúng phiên bản bài viết (revision) tồn tại tại ngày phát hành `t₀`**, không lấy bản hiện tại.
3. **Hội đồng hỏi:** *"Hệ thống lưu dữ liệu như thế nào thay cho file CSV/JSON tĩnh?"*
   - **Trả lời:** Dữ liệu thô lưu dạng Parquet và nạp vào DB có cấu trúc gồm 6 bảng chuẩn hóa (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `wiki_revisions`, `predictions`). Bảng `rating_snapshots` cho phép lưu lịch sử thay đổi điểm số theo thời gian.
4. **Hội đồng hỏi:** *"Khi demo live một bộ phim mới tinh chưa có trong DB, crawler của bạn có bị sập hay quá chậm không?"*
   - **Trả lời:** Hệ thống có chế độ `fetch_movie_ondemand()` riêng chỉ query đúng 1 `tconst`/tên phim với timeout ngắn, retry tự động và fallback lịch sự về TV2/TV5 trong dưới 15 giây.
