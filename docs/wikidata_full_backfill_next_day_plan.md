# Kế hoạch Ngày Hôm Sau — Backfill Full 54.456 Phim Wikidata Extended & Rebuild `feature_table.parquet`

> [!NOTE]
> **Trạng thái đầu ngày (Checkpoint hiện tại trên `data/movierating.duckdb`):**
> - Đã crawl xong **`12.523 / 54.456`** phim vào `source_enrichment_raw` (`source_name = 'wikidata_extended'`, `supports_as_of = TRUE`, `http_errors = 0`), gồm **100% `Val 2024` (`5.056/5.056`)** và **`7.431` phim `Train (2015–2023)`**.
> - Còn lại **`41.933` phim** chưa truy vấn (chủ yếu `Train 2015–2023`: `~35.223` phim; `Test 2025`: `~4.250` phim; `Prospective 2026+`: `~2.460` phim).
> - Tốc độ thực tế đã đo với `--batch-size 80 --sleep-seconds 1.0`: **~`7.0 phim/s`** -> tổng thời gian phần còn lại khoảng **`95–105 phút` (~`1.6 giờ`)**. Cơ chế checkpoint theo từng nguồn đảm bảo dừng giữa chừng (Ctrl+C hoặc mất mạng) vẫn **resume tiếp 100% không crawl lại**.

---

## Tổng quan luồng thực thi

```mermaid
flowchart LR
    A["Pha 1: Merge/Sync nhanh\n(0-5p)"] --> B["Pha 2: Backfill nốt 41.933 phim\n(3 chặng ~1.6h, có resume)"]
    B --> C["Pha 3: Kiểm tra phủ 100%\ntrong DuckDB (2p)"]
    C --> D["Pha 4: Rebuild feature_table.parquet\n+ Plugin sạch WD + AKAs (5-8p)"]
    D --> E["Pha 5: Re-run Ablation Val 2024\n& 4-Axis Scorecard (3p)"]
    E --> F["Pha 6: Pipeline Gate & Commit\nbáo cáo cuối cho TV3/TV4 (2p)"]
```

---

## Pha 1 — Kiểm tra môi trường & checkpoint trước khi chạy (~2 phút)

Mở PowerShell tại thư mục gốc repo `c:\Users\rivea\Documents\GitHub\movie-rating-system`:

```powershell
git status --short
uv run --no-sync python -c "import duckdb; c=duckdb.connect('data/movierating.duckdb', read_only=True); print(c.execute(\"SELECT source_name, COUNT(*) FROM source_enrichment_raw GROUP BY source_name\").fetchall()); c.close()"
```

**Điều kiện qua Pha 1:**
- `wikidata_extended` hiển thị **`12523`** (hoặc nhiều hơn nếu đã chạy thêm).
- Không có process nào khác đang giữ write-lock trên `data/movierating.duckdb`.

---

## Pha 2 — Backfill nền nốt `41.933` phim còn lại (~1.6 giờ, chia 3 chặng an toàn)

Chia làm **3 chặng độc lập** (mỗi chặng tự lưu checkpoint vào DuckDB và cập nhật [wikidata_extended_stats.json](file:///c:/Users/rivea/Documents/GitHub/movie-rating-system/docs/reports/wikidata_extended_stats.json)) để dễ theo dõi và tránh giữ phiên quá dài:

### Chặng 2A — Hoàn tất 100% tập `Train (2015–2023)` (~`35.223` phim, ~`80 phút`)
```powershell
uv run --no-sync python -m movierating.ingestion.wikidata_extended `
  --min-year 2015 --max-year 2023 --min-votes 100 `
  --batch-size 80 --sleep-seconds 1.0
```

> [!TIP]
> Nếu muốn chạy từng gói 15.000 phim để kiểm tra giữa chừng, chỉ cần thêm `--limit 15000` và chạy lặp lại lệnh cũ 3 lần — hệ thống tự bỏ qua các phim đã lưu trong `source_enrichment_raw`.

### Chặng 2B — Hoàn tất 100% tập `Test 2025` & `Prospective 2026+` (~`6.710` phim, ~`15 phút`)
```powershell
uv run --no-sync python -m movierating.ingestion.wikidata_extended `
  --min-year 2025 --min-votes 100 `
  --batch-size 80 --sleep-seconds 1.0
```

### Chặng 2C — Quét lại toàn bộ `min-year 2015` (xác nhận `newly_processed = 0`, `~5 giây`)
```powershell
uv run --no-sync python -m movierating.ingestion.wikidata_extended `
  --min-year 2015 --min-votes 100 `
  --batch-size 80 --sleep-seconds 1.0
```

**Điều kiện qua Pha 2:**
- `stored_total >= 54456` (100% cohort hợp lệ đã được truy vấn).
- `http_errors == 0` (nếu có > 0 batch lỗi do Wikidata bảo trì tạm thời, chỉ cần chạy lại Chặng 2C vì batch lỗi không lưu placeholder nên tự động retry đúng phần sót).

---

## Pha 3 — Kiểm tra chất lượng dữ liệu Bronze sau khi đủ 100% (~2 phút)

Kiểm tra tỉ lệ phủ theo từng split (`train`, `val`, `test`, `prospective`) và xác nhận không còn thiên lệch theo split:

```powershell
@'
import duckdb
con = duckdb.connect("data/movierating.duckdb", read_only=True)
rows = con.execute("""
    WITH base AS (
        SELECT m.tconst,
               CASE
                   WHEN m.start_year <= 2023 THEN '1_train'
                   WHEN m.start_year = 2024 THEN '2_val2024'
                   WHEN m.start_year = 2025 THEN '3_test2025'
                   ELSE '4_prosp2026+'
               END AS split,
               r.payload_json
        FROM movies_raw m
        JOIN (SELECT tconst, MAX(num_votes) AS mv FROM rating_snapshots GROUP BY tconst) v
          ON m.tconst = v.tconst
        LEFT JOIN source_enrichment_raw r
          ON m.tconst = r.tconst_hint AND r.source_name = 'wikidata_extended'
        WHERE m.start_year >= 2015 AND v.mv >= 100
    )
    SELECT split,
           COUNT(*) AS total,
           SUM(CASE WHEN payload_json IS NOT NULL THEN 1 ELSE 0 END) AS queried,
           SUM(CASE WHEN payload_json LIKE '%wikidata_id%' AND payload_json NOT LIKE '%"wikidata_id": null%' THEN 1 ELSE 0 END) AS found_wd,
           SUM(CASE WHEN payload_json LIKE '%earliest_pub_date%' AND payload_json NOT LIKE '%"earliest_pub_date": null%' THEN 1 ELSE 0 END) AS has_p577
    FROM base
    GROUP BY split
    ORDER BY split
""").fetchall()
for r in rows:
    print(f"{r[0]:13s} total={r[1]:5d} queried={r[2]:5d} ({r[2]/r[1]:.1%}) found_wd={r[3]/r[1]:.1%} p577={r[4]/r[1]:.1%}")
con.close()
'@ | uv run --no-sync python -
```

**Tiêu chí đạt:**
- `queried = 100.0%` trên cả 4 split (`train`, `val2024`, `test2025`, `prosp2026+`).
- `found_wd ~ 65%–75%` và `p577 ~ 45%–65%` đồng đều giữa các split (không còn chênh lệch missing-rate giữa Train và Val).

---

## Pha 4 — Quyết định gắn plugin mặc định & Rebuild `feature_table.parquet` (~5–8 phút)

> [!IMPORTANT]
> Trước khi rebuild `data/processed/feature_table.parquet` chính thức để bàn giao TV3/TV4, thống nhất phương án gắn plugin trong [transformer.py](file:///c:/Users/rivea/Documents/GitHub/movie-rating-system/src/movierating/preparation/transformer.py) (hoặc CLI runner của TV2):
> - **Lựa chọn sạch nhất (khuyến nghị từ Ablation):** gắn đồng thời `WikidataExtendedFeatureBlock.from_db(conn)` (`include_distributor_features=False`, 19 cột sạch) + `ImdbAkasFeatureBlock.from_db(conn)` (`include_count_features=False`, 7 cột sạch geo/festival) qua `extra_blocks=[...]`.
> - **Kiểm tra cột `release_month` cũ:** giữ nguyên hoặc ưu tiên `COALESCE(wd_release_month, release_month)` trong bước sau nếu muốn loại bỏ hoàn toàn cột proxy `month=12` cũ (cần đồng bộ với TV5 schema input).

Chạy rebuild bảng feature chuẩn bị (dùng đúng `all-MiniLM-L6-v2`):

```powershell
uv run --no-sync python -m movierating.preparation.transformer
```
*(hoặc script wrapper có truyền `extra_blocks=[WikidataExtendedFeatureBlock.from_db(conn), ImdbAkasFeatureBlock.from_db(conn)]` và lưu artifact `feature_table.parquet`, `feature_schema.json`, `pca_model.joblib`, `people_history_latest.parquet`).*

---

## Pha 5 — Chạy lại Ablation `Val 2024` (100% Full-Train) & 4-Axis Scorecard (~3 phút)

1. Chạy lại script Ablation trên `42.654` phim Train (nay đã đạt **100% queried**) -> `5.056` phim `Val 2024` (**tuyệt đối không đụng `Test 2025`**):
   ```powershell
   uv run --no-sync python C:\Users\rivea\.gemini\antigravity\brain\1decad7a-36a4-4b89-bc6f-914de1616e38\scratch\run_wikidata_ablation_tv3_tv4.py
   ```
2. Chạy lại 4-Axis Refactor Scorecard để chốt số liệu bàn giao:
   ```powershell
   uv run --no-sync python scripts/eval_refactor_scorecard.py --output docs/reports/refactor_after_scorecard.json
   ```

**Ngưỡng kỳ vọng sau khi phủ 100% Train (dựa trên kết quả thực nghiệm Matched-Coverage hôm nay):**
- **Full-Train `Val 2024 MAE`:** giảm từ **`0.7925`** xuống khoảng **`0.779 – 0.781`** (`-1.4%` đến `-1.6%` toàn tập).
- **Slice phim có budget / thương mại (`≥1.000 votes`):** giảm **`-6%` đến `-8%` MAE**.
- **Train-Serving Skew (`transform_single_movie` vs batch):** `< 1e-12` (kiểm tra trên *Gladiator II* và một phim có `wd_release_month` thật).
- **SHAP additivity max error:** `< 1e-12`.

---

## Pha 6 — Pipeline Gate & Commit chốt hạ (~2 phút)

```powershell
uv run --no-sync ruff check .
uv run --no-sync ruff format --check src/movierating/preparation/ src/movierating/ingestion/wikidata_extended.py tests/ scripts/
uv run --no-sync pytest tests/ -q
```

Sau khi xanh toàn bộ (`0 errors`, `131+ passed, 4 xfailed`):
- Commit các báo cáo cập nhật (`docs/reports/wikidata_extended_stats.json`, `docs/reports/ablation_wikidata_extended_val2024.json`, `docs/reports/data_funnel.json` nếu rebuild).
- **Không** commit `data/movierating.duckdb` hoặc `data/processed/*.parquet` (giữ trong `.gitignore`; chia sẻ qua release/storage riêng nếu TV3/TV4 cần file nhị phân).
- Sẵn sàng mở PR bàn giao đầy đủ TV1 + TV2 lên `main` cho TV3/TV4 bắt đầu vòng tối ưu mô hình (LightGBM/CatBoost/XGBoost + mở rộng `plot_summary` theo `rvstart = P577` thật).
