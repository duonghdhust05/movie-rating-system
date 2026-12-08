# Archive — Lưu trữ các phiên bản kế hoạch cũ (`v1.0` & `v2.0`)

Thư mục này lưu giữ nguyên trạng các phiên bản kế hoạch trước đây để đối chiếu lịch sử thiết kế hoặc khôi phục khi cần:

1. **Phiên bản `v1.0` (lưu trữ `2026-12-08`):** Kiến trúc đa nguồn (Wikipedia/Wikidata/IMDb AKAs/TMDB), 92 features, Plot Embeddings PCA và Ablation Study 4 config A/B/C/D.
2. **Phiên bản `v2.0` (lưu trữ `2026-12-09`):** Kiến trúc thuần bảng 33 cột IMDb (bỏ trường string & `birthYear`) + 4 họ GBDT/RF + Optuna tuning — đã được thay thế bởi **v3.0 (IMDb 38 Tabular + 2 Raw Text · Frozen Jina v5 Nano × TabM)** xem tại [docs/SRS.md](../docs/SRS.md).

| Thư mục / Tệp trong `expired/` | Phiên bản | Nội dung đã lưu trữ |
| :--- | :---: | :--- |
| `expired/docs/` | `v1.0` | `FEATURE_DICTIONARY.md` (92 features), `SRS.md` v1.0, `adr/0001-multi-source-ingestion-and-resolution.md`, toàn bộ 6 playbook v1.0 |
| `expired/docs_v2/` | `v2.0` | `SRS.md` v2.0 (33 features + GBDT/Optuna) và các playbook v2.0 (`00_MASTER_GUIDE`, `TV1`, `TV2`, `TV4`, `TV5`) |
| `expired/docs/reports/` | `v1.0` | `ablation_imdb_akas_val2024.json`, `ablation_wikidata_extended_val2024.json`, `acquisition_stats.json`, `data_funnel.json`, `refactor_*_scorecard.json`, `wikidata_extended_stats.json` |
| `expired/data/processed/` | `v1.0` | `feature_table.{parquet,csv}`, `feature_schema.json`, `fuzzy_audit_sample.csv`, `wikidata_processed.*`, `wikipedia_asof_processed.*`, `imdb_wikidata_processed_data.*` |
| `expired/models/` | `v1.0` | `pca_model.joblib` (Plot Embeddings PCA), `people_history_*` (bản ghép Wiki+IMDb cũ) |
| `expired/scripts/` | `v1.0` | `eval_refactor_scorecard.py` |
| `expired/src/movierating/ingestion/` | `v1.0` | Connector đa nguồn cũ (`wikidata*`, `wikipedia`, `tmdb`, `imdb_akas`, `batch_runner`, `pipeline`, `ondemand`) |
| `expired/src/movierating/preparation/` | `v1.0–v2.0` | `akas_features.py`, `matching.py`, `text_features.py`, `wikidata_extended_features.py`, `transformer.py` (v1.0), `cleaners.py` (bản còn Budget/FX & `normalize_title`) |
| `expired/src/movierating/modeling/` | `v1.0–v2.0` | `ablation.py` (v1.0), `tune.py`, `baselines_v2_stub.py`, `train_v2_stub.py` (stub GBDT/Optuna v2.0) |
| `expired/tests/` | `v1.0` | Các test đặc thù cho pipeline đa nguồn cũ và snapshot test trước tinh gọn |

> **Lưu ý:** `pyproject.toml` (`ruff`) và `pytest` (`testpaths = ["tests"]`) đã loại trừ `expired/` nên thư mục này hoàn toàn không ảnh hưởng tới quá trình chạy code, lint hay test hiện hành.
