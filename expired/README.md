# Archive — Phiên bản kế hoạch cũ (Multi-Source 92 Features & Multi-Config Ablation)

Thư mục này lưu giữ nguyên trạng **phiên bản kế hoạch cũ** và **toàn bộ thành quả của phiên bản cũ** (thu thập đa nguồn Wikipedia/Wikidata/IMDb AKAs/TMDB, 92 features, Plot Embeddings PCA, và Ablation Study 4 config A/B/C/D), được tách ra vào ngày **2026-12-08** khi dự án chốt chuyển sang **kế hoạch mới: 1 cấu hình duy nhất từ bộ 33 features IMDb sạch (`imdb_processed.parquet` / `.csv`)**.

Cấu trúc bên trong `expired/` giữ nguyên cây thư mục gốc để dễ đối chiếu hoặc khôi phục khi cần:

| Thư mục trong `expired/` | Nội dung đã lưu trữ từ kế hoạch cũ |
| :--- | :--- |
| `expired/docs/` | `FEATURE_DICTIONARY.md` (92 features), `SRS.md` (bản cũ), `adr/0001-multi-source-ingestion-and-resolution.md`, toàn bộ 6 playbook bản cũ (`HEAD`) gồm bản TV3/TV4 có Ablation 4 config |
| `expired/docs/reports/` | Các báo cáo cũ: `ablation_imdb_akas_val2024.json`, `ablation_wikidata_extended_val2024.json`, `acquisition_stats.json`, `data_funnel.json`, `refactor_*_scorecard.json`, `wikidata_extended_stats.json` |
| `expired/data/processed/` | Các file dữ liệu đa nguồn/92 cột cũ: `feature_table.{parquet,csv}`, `feature_schema.json`, `fuzzy_audit_sample.csv`, `wikidata_processed.*`, `wikipedia_asof_processed.*`, `imdb_wikidata_processed_data.*` |
| `expired/models/` | `pca_model.joblib` (Plot Embeddings PCA), `people_history_index.joblib`, `people_history_latest.parquet` (bản dựng theo bảng ghép Wiki+IMDb cũ) |
| `expired/scripts/` | `eval_refactor_scorecard.py` (script chấm 4 trục cho kiến trúc ADR-0001 cũ) |
| `expired/src/movierating/` | Các connector/feature block/ablation đa nguồn cũ (`ingestion/{wikidata,wikidata_extended,wikipedia,tmdb,imdb_akas,batch_runner,pipeline,ondemand}.py`, `preparation/{akas_features,matching,text_features,wikidata_extended_features,transformer}.py`, `modeling/ablation.py`) |
| `expired/tests/` | Các test đặc thù cho pipeline đa nguồn cũ và bản snapshot các test contract/ml_invariant trước khi tinh gọn sang bộ 33 features IMDb |

> **Lưu ý:** `pyproject.toml` (`ruff`) và `pytest` (`testpaths = ["tests"]`) đã loại trừ `expired/` nên thư mục này hoàn toàn không ảnh hưởng tới quá trình chạy code, lint hay test của kế hoạch mới.
