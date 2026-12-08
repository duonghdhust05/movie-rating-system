# Feature Dictionary & Lineage Specification (92 Features)

> **Tài liệu liên quan:** [SRS.md](./SRS.md) | [ADR-0001](./adr/0001-multi-source-ingestion-and-resolution.md) | [Playbook TV2](./playbooks/TV2_data_prep_features.md) | [Playbook TV3](./playbooks/TV3_eda_modeling.md)
> **Nguồn chân lý Schema:** `data/processed/feature_schema.json` & `data/processed/feature_table.parquet` (`54.456` phim, `97` cột = `5` metadata + `92` features).
> **Bằng chứng Ablation `Val 2024`:** [ablation_wikidata_extended_val2024.json](./reports/ablation_wikidata_extended_val2024.json) (`MAE` giảm từ `0.7925` ở 66 cột lõi xuống **`0.7819`** ở 92 cột sạch; `RMSE = 1.0521`, `R² = 0.4440`).

---

## 1. Cấu trúc tổng thể: Vì sao có đúng `92` Features?

Tập dữ liệu Gold (`feature_table.parquet`) được sinh bởi [`FeatureTransformer`](../src/movierating/preparation/transformer.py) theo kiến trúc **Core + OCP `FeatureBlock` Plugins** ([ADR-0001](./adr/0001-multi-source-ingestion-and-resolution.md)):

| Khối (Block) | Số cột | Nguồn gốc chính | Mục đích & Trạng thái Anti-Leakage |
| :--- | :---: | :--- | :--- |
| **Metadata** *(KHÔNG đưa vào `X`)* | `5` | IMDb TSV + `cohort.py` | Định danh (`tconst`), tách tập theo năm (`release_year`, `split`), nhãn (`target_rating`) và metadata đánh giá (`eval_num_votes`). |
| **Core Features (TV2 lõi)** | **`66`** | IMDb TSV + `wiki_revisions` (`as-of t₀`) + `credits_raw` + `all-MiniLM-L6-v2`/PCA | Khung đặc trưng nền tảng: Thời lượng & tháng (`2`), Ngân sách (`3`), Hãng (`1`), Quốc gia (`11`), Thể loại (`26`), Lịch sử đạo diễn/diễn viên `as-of t₀` (`6`), Độ dài & Embedding tóm tắt nội dung (`17`). |
| **Plugin #1: `WikidataExtendedFeatureBlock`** | **`19`** | Bronze `source_enrichment_raw` (`source_name='wikidata_extended'`, `supports_as_of=True`, phủ 100% query `54.456` phim) | Bổ sung tín hiệu sạch tồn tại tại `t₀`: ngày công chiếu sớm nhất `MIN(P577)` (`3`), franchise `P179` (`1`), ngôn ngữ gốc `P364` (`10`), ngân sách & hãng bổ sung `P2130`/`P272` (`4`), cờ thiếu nguồn (`1`). **Mặc định khóa 4 cột `P750` chống proxy leakage.** |
| **Plugin #2: `ImdbAkasFeatureBlock`** | **`7`** | Bronze `source_enrichment_raw` (`source_name='imdb_akas'`, phủ 100% cohort) | Bổ sung tín hiệu thị trường phát hành trọng điểm (`US/GB/JP/IN/FR`, `5`), cờ liên hoan phim (`1`), cờ thiếu nguồn (`1`). **Mặc định khóa 4 cột đếm số lượng AKAs chống proxy leakage.** |
| **Tổng đặc trưng đầu vào `X`** | **`92`** | `66 + 19 + 7 = 92` | 100% vượt qua `assert_no_forbidden_columns()`, `0` giá trị `Inf/-Inf`, khớp batch-vs-single serving. |

---

## 2. Năm cột Metadata (Tuyệt đối KHÔNG đưa vào ma trận `X`)

> TV3 luôn dùng hàm [`extract_feature_matrix(feature_table)`](../src/movierating/preparation/cohort.py) để tự động tách sạch 5 cột dưới đây trước khi fit model.

| # | Tên cột | `dtype` | Nguồn gốc | Vai trò |
| :-: | :--- | :--- | :--- | :--- |
| M1 | `tconst` | `string` | IMDb `title.basics` | Khóa chính duy nhất của phim (`54.456` giá trị duy nhất). |
| M2 | `release_year` | `int64` | IMDb `startYear` (`>= 2015`) | Dùng để chia tập thời gian (`split_by_year`) và vẽ xu hướng EDA theo năm. |
| M3 | `split` | `string` | `assign_temporal_split()` | Nhãn tập: `train` (`<=2023`: `42.654`), `val` (`2024`: `5.056`), `test` (`2025`: `4.278`), `prospective` (`>=2026`: `2.468`). |
| M4 | `target_rating` | `float64` | IMDb `title.ratings` (`averageRating`) | **Nhãn mục tiêu `y`** (`1.0–10.0`, trung bình `5.78`). |
| M5 | `eval_num_votes` | `int64` | IMDb `title.ratings` (`numVotes >= 100`) | Chỉ dùng cho **slice evaluation** của TV4 (`100–999` vs `>=1000`) và thử nghiệm **`sample_weight`** ngoài `X` của TV3. Bị chặn nếu lọt vào `X`. |

---

## 3. Danh mục chi tiết 92 Features (Nguồn gốc, Số liệu thực tế & Lý do thiết kế)

### Nhóm 1 — Thời lượng & Thời điểm phát hành lõi (`2` cột: #1–#2)

| # | Tên cột | `dtype` | Phủ thực tế (`54.4k`) | Nguồn gốc & Module xử lý | Lý do đưa vào & Lưu ý cho TV3 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `runtime_minutes` | `float64` | `98.7%` non-null (`30–359`, TB `102`) | IMDb `movies_raw.runtime_minutes` $\rightarrow$ `_vectorized_clean_runtime()` ([transformer.py](../src/movierating/preparation/transformer.py)) | **Top 3 SHAP quan trọng nhất.** Thời lượng phản ánh cấu trúc kể chuyện và quy mô đầu tư (phim quá ngắn `<30` hoặc dị biệt `>360` phút được làm sạch về `NaN`). |
| 2 | `release_month` | `float64` | `11.0%` non-null (100% là `12.0`) | `wiki_revisions.as_of_date` $\rightarrow$ `_vectorized_release_month()` ([transformer.py](../src/movierating/preparation/transformer.py)) | Thiết kế ban đầu để lấy tháng phát hành từ `as_of_date`. **Lưu ý quan trọng cho TV3:** Do batch `wiki_revisions` (`6.005` phim) mặc định gán ngày `YYYY-12-31`, cột này hiện chỉ mang giá trị `12.0` hoặc `NaN` (đóng vai trò cờ phim đã có bản ghi `wiki_revisions`). **Hãy ưu tiên nhóm `wd_release_month` (#70–#72) để phản ánh mùa vụ công chiếu thật.** |

### Nhóm 2 — Ngân sách & Quy mô sản xuất lõi (`4` cột: #3–#6)

| # | Tên cột | `dtype` | Phủ thực tế (`54.4k`) | Nguồn gốc & Module xử lý | Lý do đưa vào & Lưu ý cho TV3 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 3 | `budget_usd` | `float64` | `4.2%` non-null (`0.05` – `5.01e11`) | `wiki_revisions` (`budget_amount`/`budget_currency` từ Wikidata `P2130`, fallback `budget_raw` từ Wikipedia Infobox `as-of t₀`) $\rightarrow$ `_vectorized_budget_features()` ([cleaners.py](../src/movierating/preparation/cleaners.py), [transformer.py](../src/movierating/preparation/transformer.py)) | Ngân sách sản xuất quy đổi về USD phản ánh mức đầu tư kỹ xảo, bối cảnh, ekip. **Lưu ý cho TV3:** Có một số outlier rất lớn từ chuỗi raw Wikipedia; GBDT ít bị ảnh hưởng nhưng mô hình tuyến tính/RF nên ưu tiên `log_budget_usd` hoặc `wd_ext_budget_usd`. |
| 4 | `log_budget_usd` | `float64` | `4.2%` non-null (`0.05–26.9`, TB `15.4`) | `log1p(budget_usd)` ([transformer.py](../src/movierating/preparation/transformer.py)) | Ngân sách phim phân bố lệch phải cực mạnh (từ vài chục nghìn đến hàng trăm triệu USD). Biến đổi log nén đuôi dài giúp mô hình học quan hệ trơn hơn. |
| 5 | `is_budget_missing` | `int64` | `100%` (`95.83%` = `1`) | `1` nếu `budget_usd` là `NaN`, ngược lại `0` | **Tín hiệu thiếu có thông tin (*Missing Not At Random*):** Phim không công bố ngân sách đa phần là phim indie/địa phương/kinh phí thấp, có phân bố điểm và phương sai khác hẳn phim bom tấn. |
| 6 | `num_production_companies` | `int64` | `100%` (`5.22%` > 0, max `12`) | Đếm số hãng trong `wiki_revisions.production_companies` (Wikidata `P272` / Wikipedia Infobox `studio`) | Phim hợp tác nhiều hãng sản xuất (co-production) thường có nguồn lực phân phối và quy trình kiểm duyệt kịch bản chặt chẽ hơn. |

### Nhóm 3 — Quốc gia sản xuất lõi (`11` cột: #7–#17)

| # | Tên cột | `dtype` | Phủ thực tế (`>0 %`) | Nguồn gốc & Module xử lý | Lý do đưa vào |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 7–16 | `country_United_States`, `country_United_Kingdom`, `country_India`, `country_France`, `country_Canada`, `country_Japan`, `country_Germany`, `country_South_Korea`, `country_China`, `country_Italy` | `int64` | `US 6.23%`, `IN 1.72%`, `UK 1.29%`, `FR 0.77%`, `DE 0.41%`, `CA 0.40%`, `JP 0.25%`, `KR 0.19%`, `IT 0.18%`, `CN <0.01%` | `wiki_revisions.countries` (Wikidata `P495` / Wikipedia Infobox `country` `as-of t₀`) $\rightarrow$ Multi-hot Top 10 nền điện ảnh lớn nhất ([transformer.py](../src/movierating/preparation/transformer.py)) | Thị hiếu chấm điểm IMDb khác biệt rõ theo nền điện ảnh (vd phim Ấn Độ/Hàn Quốc/Nhật Bản/Mỹ có đường phân bố điểm trung bình khác nhau). Dùng multi-hot vì một phim có thể đồng sản xuất bởi nhiều quốc gia. |
| 17 | `country_Other` | `int64` | `2.13%` | `1` nếu phim có quốc gia sản xuất không thuộc Top 10 trên | Gom đuôi dài quốc gia nhỏ để tránh nổ số chiều (curse of dimensionality) và chống overfit. |

### Nhóm 4 — Thể loại phim IMDb (`26` cột: #18–#43)

| # | Tên cột | `dtype` | Phủ thực tế (`>0 %`) | Nguồn gốc & Module xử lý | Lý do đưa vào & Lưu ý cho TV3 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 18–43 | `genre_Action`, `genre_Adventure`, `genre_Animation`, `genre_Biography`, `genre_Comedy`, `genre_Crime`, `genre_Documentary`, `genre_Drama`, `genre_Family`, `genre_Fantasy`, `genre_Film_Noir`, `genre_Game_Show`, `genre_History`, `genre_Horror`, `genre_Music`, `genre_Musical`, `genre_Mystery`, `genre_News`, `genre_Romance`, `genre_Sci_Fi`, `genre_Short`, `genre_Sport`, `genre_Talk_Show`, `genre_Thriller`, `genre_War`, `genre_Western` | `int64` | `100%` non-null. Cao nhất: `Drama 47.1%`, `Comedy 27.0%`, `Thriller 16.0%`, `Horror 13.9%`, `Documentary 12.9%`, `Action 12.8%`, `Romance 10.8%` | IMDb `movies_raw.genres` (chuỗi phân tách bởi dấu phẩy, tối đa 3 thể loại/phim) $\rightarrow$ Multi-hot theo đúng 26 thể loại chuẩn `IMDB_GENRES` ([cleaners.py](../src/movierating/preparation/cleaners.py)) | **Nhóm đặc trưng mạnh nhất của IMDb cơ bản** (`genre_Documentary`, `genre_Horror`, `genre_Drama`, `genre_Action` đều nằm trong Top 9 SHAP). Thể loại quyết định mặt bằng điểm cơ sở (Documentary/Animation thường cao hơn Horror ~1.5–2.0 điểm). **Lưu ý EDA cho TV3:** `genre_Film_Noir` và `genre_Short` hiện có `0%` dương trong cohort `movie >= 2015` (phương sai = 0), nên loại trừ khi tính hệ số tương quan Pearson để tránh `NaN`. |

### Nhóm 5 — Lịch sử Đạo diễn & Diễn viên `as-of t₀` (`6` cột: #44–#49)

| # | Tên cột | `dtype` | Phủ thực tế (`54.4k`) | Nguồn gốc & Module xử lý | Lý do đưa vào & Chống Leakage |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 44 | `director_prev_movies_count` | `int64` | `100%` (`38.37%` > 0, max `40`, TB `1.01`) | `credits_raw` (`category='director'`) + `movies_raw` + `rating_snapshots` $\rightarrow$ `compute_director_history_asof()` ([history_features.py](../src/movierating/preparation/history_features.py)) | Đo thâm niên/kinh nghiệm của đạo diễn **trước năm/ngày phát hành `t₀`** (chỉ đếm các phim khác có `other_year < year` và `num_votes >= 100`). |
| 45 | `director_prev_avg_rating` | `float64` | `38.4%` non-null (`1.0–9.3`, TB `5.80`) | Trung bình `average_rating` các phim quá khứ hợp lệ của đạo diễn ([history_features.py](../src/movierating/preparation/history_features.py)) | **Top 5 SHAP.** Phong độ lịch sử của đạo diễn là tín hiệu mạnh và hoàn toàn hợp lệ trước công chiếu. Giữ `NaN` (không `fillna(0)`) khi là đạo diễn mới để tránh làm méo phân bố. |
| 46 | `is_debut_director` | `int64` | `100%` (`61.63%` = `1`) | `1` nếu `director_prev_movies_count == 0`, ngược lại `0` | Giúp mô hình cây tách riêng hành vi của đạo diễn lần đầu làm phim điện ảnh (nhóm có độ bất định cao nhất: `MAE ~ 0.893` so với `0.685` ở đạo diễn kỳ cựu). |
| 47 | `cast_top3_prev_movies_sum` | `int64` | `100%` (`69.27%` > 0, max `240`, TB `9.37`) | `credits_raw` (`category IN ('actor','actress')`, `ordering <= 3`) $\rightarrow$ `compute_cast_history_asof()` ([history_features.py](../src/movierating/preparation/history_features.py)) | Tổng số phim hợp lệ trước `t₀` của 3 diễn viên chính (đo độ dày kinh nghiệm dàn cast). |
| 48 | `cast_top3_prev_avg_rating` | `float64` | `69.3%` non-null (`1.1–9.4`, TB `5.70`) | Trung bình điểm lịch sử `as-of t₀` của tối đa 3 diễn viên chính ([history_features.py](../src/movierating/preparation/history_features.py)) | **#1 SHAP quan trọng nhất toàn mô hình (`mean |SHAP| = 0.234`).** Thay thế hợp pháp cho dữ liệu mạng xã hội (vốn hay dính leakage), phản ánh năng lực chọn kịch bản và sức hút chuyên môn của dàn diễn viên. |
| 49 | `is_debut_cast` | `int64` | `100%` (`30.73%` = `1`) | `1` nếu cả 3 diễn viên chính chưa có phim quá khứ hợp lệ | Cờ báo hiệu dàn diễn viên mới hoàn toàn (giữ `cast_top3_prev_avg_rating = NaN`). |

### Nhóm 6 — Ngữ nghĩa Tóm tắt Nội dung — Plot Text Embeddings (`17` cột: #50–#66)

| # | Tên cột | `dtype` | Phủ thực tế (`54.4k`) | Nguồn gốc & Module xử lý | Lý do đưa vào & Chống Leakage |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 50 | `plot_char_len` | `int64` | `100%` (`9.89%` > 0, max `5.620`) | Độ dài ký tự của `wiki_revisions.plot_summary` (bản MediaWiki `rvdir=older` tại `t₀`) | Đo mức độ đầy đủ của phần giới thiệu bài viết Wikipedia trước ngày công chiếu (phim được quan tâm rộng rãi thường có tóm tắt dài hơn trước ngày ra rạp). |
| 51–66 | `plot_emb_0` .. `plot_emb_15` | `float64` | `100%` non-null & hữu hạn (`0` NaN/Inf) | `plot_summary` (fallback `"<primary_title> - <genres>"` khi thiếu) $\rightarrow$ `sentence-transformers` (`all-MiniLM-L6-v2`, 384 chiều) $\rightarrow$ **`PCA(n_components=16)` chỉ fit trên `train <= 2023`** ([text_features.py](../src/movierating/preparation/text_features.py)) | Nắm bắt chủ đề, sắc thái nội dung và thông tin ẩn trong tên phim/tóm tắt mà 26 thể loại thô không diễn tả hết (`plot_emb_1`, `plot_emb_2`, `plot_emb_0` đều lọt Top 15 SHAP). Nén về 16 chiều bằng PCA giúp tránh overfit trên dữ liệu bảng và giữ tốc độ train/inference nhanh. |

### Nhóm 7 — Plugin #1: Wikidata Extended `as-of t₀` (`19` cột: #67–#85)

> **Nguồn gốc:** Bảng Bronze `source_enrichment_raw` (`source_name = 'wikidata_extended'`, `supports_as_of = TRUE`), truy vấn SPARQL phủ **100%** cohort (`54.456/54.456` phim, `0` lỗi HTTP, tỷ lệ tìm thấy thực thể Wikidata `71.78%`).
> **Module xử lý:** [`WikidataExtendedFeatureBlock`](../src/movierating/preparation/wikidata_extended_features.py) (cắm vào `FeatureTransformer` theo chuẩn OCP ADR-0001).

| # | Tên cột | `dtype` | Phủ thực tế (`54.4k`) | Thuộc tính Wikidata & Công thức | Lý do đưa vào |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 67 | `wd_release_month` | `float64` | `58.7%` non-null (`1.0–12.0`) | `MIN(P577)` (*publication date* sớm nhất) | **Khắc phục triệt để giới hạn của cột `release_month` cũ.** Phản ánh mùa vụ phát hành thực sự (mùa hè bom tấn T5–T7, mùa giải thưởng Oscar T10–T12, "dump months" T1–T2). Lọt Top 13 SHAP. |
| 68–69 | `wd_release_month_sin`, `wd_release_month_cos` | `float64` | `58.7%` non-null (`[-1.0, 1.0]`) | $\sin(2\pi(m-1)/12)$, $\cos(2\pi(m-1)/12)$ | Biểu diễn tuần hoàn chu kỳ 12 tháng để mô hình nhận biết Tháng 12 liền kề Tháng 1 (không bị đứt gãy khoảng cách `12 - 1 = 11`). |
| 70 | `wd_is_franchise` | `float64` | `71.8%` non-null (`1.33%` = `1`) | `P179` (*part of the series*): `1.0` nếu thuộc series/franchise | Phân biệt phim thuộc thương hiệu sẵn có (sequel/cinematic universe) với phim độc lập — nhóm franchise có kỳ vọng khán giả và hành vi chấm điểm khác biệt. |
| 71–80 | `wd_lang_en`, `wd_lang_hi`, `wd_lang_ja`, `wd_lang_ko`, `wd_lang_fr`, `wd_lang_es`, `wd_lang_zh`, `wd_lang_de`, `wd_lang_it`, `wd_lang_other` | `float64` | `71.8%` non-null (`en 19.8%`, `other 19.4%`, `fr 4.0%`, `es 3.8%`, `de 2.3%`, `ja 2.3%`, `hi 1.8%`, `ko 1.5%`, `it 1.4%`, `zh 0.9%`) | `P364` (*original language of film*) $\rightarrow$ Multi-hot 9 ngôn ngữ chính + `other` | Phủ tới **`52.65%`** toàn cohort (gấp ~5 lần độ phủ cột `country_*` cũ). Ngôn ngữ gốc là đặc trưng tĩnh hoàn toàn sạch tại `t₀` (`wd_lang_en` lọt Top 15 SHAP), phân tách rõ thị trường Hollywood vs quốc tế. |
| 81–83 | `wd_ext_budget_usd`, `wd_ext_log_budget_usd`, `wd_ext_has_budget` | `float64` | `budget`: `3.0%` non-null (`$1–$480M`, TB `$41.8M`); `has_budget`: `71.8%` non-null | `P2130` (*cost*) quy đổi USD qua `resolve_budget_to_usd()` + `log1p()` + cờ nhị phân | Bổ sung ngân sách có cấu trúc trên 100% cohort (sạch hơn, không có outlier `5e11` như chuỗi raw Wikipedia). |
| 84 | `wd_ext_num_companies` | `float64` | `71.8%` non-null (`13.08%` > 0, max `12`) | Đếm số hãng sản xuất từ `P272` (*production company*) | Mở rộng độ phủ hãng sản xuất từ `5.2%` lên `13.1%` trên toàn bộ `54.456` phim. |
| 85 | `is_wd_ext_missing` | `float64` | `100%` non-null (`28.22%` = `1`) | `1.0` nếu phim không có thực thể trên Wikidata, ngược lại `0.0` | **Tín hiệu độ nổi bật (*Notability*):** Phim không tồn tại mục từ Wikidata có sai số và mặt bằng điểm khác biệt rõ rệt (`missing_wd_ext_mae = 0.980` vs `has_wd_ext_mae = 0.685`). |

### Nhóm 8 — Plugin #2: IMDb AKAs Clean Geo/Festival (`7` cột: #86–#92)

> **Nguồn gốc:** IMDb `title.akas.tsv.gz` nạp vào Bronze `source_enrichment_raw` (`source_name = 'imdb_akas'`, `235.958` dòng, phủ `100%` cohort).
> **Module xử lý:** [`ImdbAkasFeatureBlock`](../src/movierating/preparation/akas_features.py) (mặc định `include_count_features=False`).

| # | Tên cột | `dtype` | Phủ thực tế (`54.4k`) | Quy tắc trích xuất | Lý do đưa vào & Giá trị thực nghiệm |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 86–90 | `akas_has_us`, `akas_has_gb`, `akas_has_jp`, `akas_has_in`, `akas_has_fr` | `float64` | `US 88.2%`, `GB 85.9%`, `IN 75.1%`, `FR 34.1%`, `JP 31.3%` | Cờ nhị phân `1.0/0.0` phim có bản phát hành/tiêu đề đăng ký tại 5 thị trường điện ảnh trọng điểm (`US`, `GB`, `JP`, `IN`, `FR`) | Phản ánh phạm vi thị trường mục tiêu của phim với độ phủ 100% (bù đắp phần thiếu của `country_*` cũ). Kết hợp cùng `WikidataExtended` sạch giúp giảm `Val 2024 MAE` từ `0.7872` xuống **`0.7819`** (`-1.35%` toàn tập, `-2.03%` ở nhóm `votes >= 1000`). |
| 91 | `akas_has_festival` | `float64` | `100%` (`6.98%` = `1`) | `1.0` nếu trường `types` của AKAs có gắn nhãn `festival` | **Lọt Top 12 SHAP (`mean |SHAP| = 0.032`).** Phim ra mắt tại các liên hoan phim (Cannes, Sundance, Venice, TIFF...) thường mang tính nghệ thuật cao và mặt bằng điểm phê bình cao hơn phim thương mại thông thường. |
| 92 | `is_akas_missing` | `float64` | `100%` (`0.00%` = `1` trên batch) | `1.0` nếu không có bản ghi `imdb_akas` trong Bronze | Đảm bảo nhất quán khi phục vụ phim mới tinh ở chế độ `on-demand` (khi chưa kịp có dòng trong `title.akas.tsv.gz`). |

---

## 4. Các đặc trưng ĐÃ CỐ Ý LOẠI BỎ / KHÓA MẶC ĐỊNH (Để TV3 nắm rõ khi viết báo cáo & bảo vệ)

| Nhóm bị loại / khóa | Các cột cụ thể | Lý do loại bỏ |
| :--- | :--- | :--- |
| **1. Cột cấm tuyệt đối (`FORBIDDEN_LEAKAGE_COLUMNS`)** | `num_votes`, `numVotes`, `average_rating`, `averageRating`, `target_rating`, `worldwide_gross`, `domestic_gross`, `awards`, `num_user_reviews`, `num_critic_reviews`, `eval_num_votes` | **Direct Future Leakage:** Chỉ phát sinh sau khi phim đã công chiếu nhiều tuần/tháng. Bị chặn tự động bởi `assert_no_forbidden_columns()`. |
| **2. Nhóm Wikidata `P750` (khóa mặc định trong `WikidataExtendedFeatureBlock`)** | `wd_num_distributors`, `wd_dist_major`, `wd_dist_prestige`, `wd_dist_streaming` | **Post-Release VOD Proxy Leakage:** Kiểm toán trên tập Train cho thấy `wd_num_distributors` có `corr_with_log_votes = 0.532–0.661` (phim nổi tiếng sau công chiếu mới được nhiều nền tảng streaming/VOD mua lại). Khóa mặc định `include_distributor_features=False`; chỉ bật khi TV3/TV4 làm ablation có kiểm soát. |
| **3. Nhóm đếm IMDb AKAs (khóa mặc định trong `ImdbAkasFeatureBlock`)** | `akas_num_titles`, `akas_log_num_titles`, `akas_num_regions`, `akas_num_languages` | **Popularity Proxy Leakage:** Kiểm toán cho thấy `akas_log_num_titles` có `corr_with_log_votes = 0.765` (phim ăn khách sau chiếu mới được dịch/phát hành thêm nhiều quốc gia). Khóa mặc định `include_count_features=False`. |

---

## 5. Hướng dẫn thực chiến cho TV3 khi dùng 92 Features

1. **Cách chia 5 cấu hình Ablation Study (`src/movierating/modeling/ablation.py`):**
   - **Config A (IMDb cơ bản — `27` cột):** `runtime_minutes` + `genre_*` (`26` cột).
   - **Config B (+ Lịch sử Cast/Crew `as-of t₀` — `33` cột):** Config A + Nhóm 5 (`6` cột).
   - **Config C (+ Budget, Country, Company — `49` cột):** Config B + `release_month` + Nhóm 2 (`4` cột) + Nhóm 3 (`11` cột).
   - **Config D (+ Plot Embeddings — `66` cột lõi):** Config C + Nhóm 6 (`17` cột).
   - **Config E (+ Multi-Source Clean Plugins — đủ `92` cột):** Config D + Nhóm 7 (`19` cột `WikidataExtended`) + Nhóm 8 (`7` cột `ImdbAkas`).
2. **Xử lý `NaN` theo từng họ thuật toán:**
   - **LightGBM / XGBoost / CatBoost:** Nhận trực tiếp `NaN` tự nhiên (không cần imputer), tận dụng tối đa ý nghĩa của `NaN` kết hợp cờ `is_budget_missing`, `is_debut_director`, `is_wd_ext_missing`.
   - **RandomForest / Linear / Ridge:** Bắt buộc bọc `SimpleImputer(strategy="median")` trong `sklearn.pipeline.Pipeline` (chỉ fit trên `train <= 2023`).
3. **3 lưu ý dữ liệu thực tế cho EDA & Modeling:**
   - **Cột `release_month` (#2) vs `wd_release_month` (#67):** Khi vẽ biểu đồ EDA theo tháng phát hành, TV3 **phải dùng `wd_release_month`**, không dùng `release_month` cũ (vì chỉ có giá trị `12.0`).
   - **Hai cột hằng `genre_Film_Noir` và `genre_Short`:** Đều có 0 phim dương trong cohort `>= 2015`; bỏ qua 2 cột này khi vẽ heatmap tương quan để tránh hàng/cột `NaN`.
   - **Outlier ở `budget_usd` (#3):** Khi trực quan hóa phân bố ngân sách hoặc train mô hình nhạy cảm ngoại lai, ưu tiên `log_budget_usd` hoặc `wd_ext_budget_usd` (max `$480M`).
