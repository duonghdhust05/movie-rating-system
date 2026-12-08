# Playbook & WBS TV1 — Data Engineering (IMDb Acquisition & Storage)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v3.0:** [SRS.md §4.1 & §5](../SRS.md) | **16 Trường bàn giao TV1 → TV2:** [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md)  
> **Nhánh Git:** `feat/tv1-data-engineering`  
> **Thư mục sở hữu:** [src/movierating/storage/](../../src/movierating/storage/) & [src/movierating/ingestion/](../../src/movierating/ingestion/)  
> **Phạm vi v3.0 (2026-12-09):** Vận hành pipeline IMDb Non-Commercial chính chủ (`imdb_tsv.py`, `ondemand.py`, `snapshot_job.py`), giữ trọn đủ 16 trường IMDb gồm cả `people_raw` (`primary_name`, `birth_year`, `primary_profession`) và vai trò `writer` phục vụ kiến trúc **38 Tabular + 2 Text (Jina v5 Nano × TabM)**. Các connector đa nguồn cũ đã lưu trữ tại `expired/src/movierating/ingestion/`.

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **Data Engineer** phụ trách tầng thu thập hợp pháp và lưu trữ dữ liệu gốc IMDb:
- **Nhận từ ai:** Không phụ thuộc code thành viên khác; tuân thủ Raw DB Contract trong [config.py](../../src/movierating/config.py), [schemas.py](../../src/movierating/schemas.py) và [db.py](../../src/movierating/storage/db.py).
- **Bàn giao cho ai:**
  1. **TV2:** Cơ sở dữ liệu `data/processed/movierating.duckdb` chứa đủ 4 bảng IMDb (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`) với đúng 16 trường chuẩn trong [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md).
  2. **TV5:** Hàm `fetch_movie_ondemand(imdb_id, title, release_year, as_of_date, db_conn)` ([ondemand.py](../../src/movierating/ingestion/ondemand.py)) tra cứu nhanh metadata + `director_nconsts`, `writer_nconsts`, `cast_nconsts` (xếp theo `ORDER BY COALESCE(ordering, 2147483647) ASC, nconst ASC`) + `people_meta` từ DuckDB, ném `MovieNotFoundError` khi không thấy phim.
  3. **TV4:** Tác vụ `run_rating_snapshot_job()` ([snapshot_job.py](../../src/movierating/ingestion/snapshot_job.py)) cập nhật `rating_snapshots` hằng tuần cho các phim trong bảng `predictions` ở bước Prospective Live Eval.

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v3.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Phụ thuộc / Handoff | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`W1.1`** | Khởi tạo & quản lý lược đồ CSDL (`movies_raw`, `people_raw`, `credits_raw`, `rating_snapshots`, `predictions`) hỗ trợ `DATABASE_URL`, 100% parameterized SQL `?`. | `FR-DE-01`, `NFR-SC-01`, `NFR-MT-01` | [db.py](../../src/movierating/storage/db.py): `get_connection()`, `init_db()`, `ensure_schema()` | `test_db_contract.py` & `test_get_connection_rejects_invalid_urls` xanh 100%. | Mở khóa TV2, TV4, TV5 | `Verified` |
| **`W1.2`** | Streaming download & nạp idempotent 4 file IMDb TSV (`title.basics`, `title.ratings`, `title.principals`, `name.basics`), xử lý `\N`, lọc `titleType='movie'`, `isAdult=0`, `startYear>=2015`, giữ 4 vai trò (`director`, `actor`, `actress`, `writer`), ghi append-only `rating_snapshots`. | `FR-DE-02`, `NFR-RL-01`, `NFR-MT-01` | [imdb_tsv.py](../../src/movierating/ingestion/imdb_tsv.py): `download_imdb_tsv()`, `ingest_imdb_to_db()` | Nạp `236,029` phim raw (`126,036` có rating, `54,456` `>= 100` votes); chạy lại cùng ngày `0` bản ghi trùng (`test_determinism_idempotency.py` xanh). | Bàn giao DB + 16 trường → TV2 | `Verified` |
| **`W1.3`** | Xuất 2 file staged CSV 16 trường chuẩn bàn giao TV1 → TV2 đối chiếu đầy đủ [TV1_TV2_IMDB_FIELDS.md](../../data/sample/TV1_TV2_IMDB_FIELDS.md). | `FR-DE-02` | `data/processed/imdb_tv1_tv2_fields.csv` (`126,036` phim), `imdb_tv1_tv2_fields_votes100.csv` (`54,456` phim) | Đủ 16 cột gốc, không thiếu `tconst`/`averageRating`/`numVotes`. | Bàn giao TV2 | `Verified` |
| **`W1.4`** | Cài đặt `fetch_movie_ondemand()` tra cứu DuckDB theo `imdb_id` hoặc `(title, release_year)`, trả kèm `primary_title`, `director_nconsts`, `writer_nconsts`, `cast_nconsts` (tie-break `nconst ASC`) & `people_meta` cho nhóm nhân sự được chọn, ném `MovieNotFoundError` khi không thấy. | `FR-DE-03`, `NFR-PF-01`, `NFR-SC-01` | [ondemand.py](../../src/movierating/ingestion/ondemand.py): `fetch_movie_ondemand()`, `MovieNotFoundError` | `test_fetch_movie_ondemand_*` & `test_real_service_e2e.py` xanh 100%; tra cứu + transform thực tế `~35 ms`. | Bàn giao TV5 (`RealPredictionService`) | `Verified` |
| **`W1.5`** | Vận hành định kỳ `run_rating_snapshot_job()` tải lại `title.ratings.tsv.gz` và nối thêm bản ghi theo ngày mới vào `rating_snapshots` cho mọi `tconst` đã nằm trong bảng `predictions`. | `FR-DE-04`, `NFR-RL-01` | [snapshot_job.py](../../src/movierating/ingestion/snapshot_job.py): `run_rating_snapshot_job()` | Unit test xanh; chạy thực tế cho `10–20` phim mới `2026+` cùng TV4. | Phối hợp TV4 Wave 3 | `Verified (Unit)` / `Pending Live Run` |

---

## 3. Lệnh vận hành & Kiểm thử (3-Tier Pipeline Gate)

```bash
# Nạp lại 4 file IMDb TSV vào DuckDB
uv run python -m movierating.ingestion.imdb_tsv --min-year 2015 --db-url duckdb:///data/processed/movierating.duckdb

# Cập nhật snapshot rating cho các phim đã dự đoán (Prospective Eval)
uv run python -m movierating.ingestion.snapshot_job

# Chạy bộ test & lint của TV1
uv run ruff check src/movierating/storage src/movierating/ingestion tests/unit/test_ingestion_connectors.py tests/contracts/test_db_contract.py
uv run pytest tests/contracts/test_config_and_schemas.py tests/contracts/test_db_contract.py tests/unit/test_ingestion_connectors.py tests/ml_invariants/test_determinism_idempotency.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Tại sao nhóm dùng file `.tsv.gz` của IMDb thay vì crawl HTML từ trang web IMDb?"*
   - **Trả lời:** IMDb Non-Commercial Datasets (`datasets.imdbws.com`) là nguồn chính chủ hợp pháp cho nghiên cứu, tải nhanh dạng streaming, sạch schema, không bị WAF chặn và phủ 100% phim mà không bị thiên lệch chọn mẫu.
2. **Hội đồng hỏi:** *"Nếu chạy lại pipeline nạp IMDb nhiều lần thì bảng `rating_snapshots` hay `credits_raw` có bị nhân đôi dòng không?"*
   - **Trả lời:** Không — `movies_raw`, `people_raw`, `rating_snapshots` dùng `INSERT OR REPLACE` theo khóa chính (`(tconst, snapshot_date)` cho snapshots), còn `credits_raw` xóa/nạp nguyên tử theo tập `tconst` đang cập nhật, đã kiểm chứng idempotent trong `test_determinism_idempotency.py`.
3. **Hội đồng hỏi:** *"Hệ thống theo dõi điểm thật của phim mới năm 2026 bằng cách nào?"*
   - **Trả lời:** TV1 cung cấp `snapshot_job.py` tải lại `title.ratings.tsv.gz` theo lịch và chỉ ghi bổ sung các `tconst` đã được lưu trong bảng `predictions` vào `rating_snapshots` (append-only theo `snapshot_date`) để TV4 đối chiếu `Predicted vs. Actual`.
