# Architecture Decision Records & Governance History

## Decision Log

| ADR / Milestone | Title | Status | Date | Reference |
| :--- | :--- | :---: | :---: | :--- |
| **0001** | Multi-Source Ingestion (Bronze), Entity Resolution & Survivorship Policy *(v1.0 — 92 features)* | `Superseded` | `2026-12-05` | [expired/docs/adr/0001-multi-source-ingestion-and-resolution.md](../../expired/docs/adr/0001-multi-source-ingestion-and-resolution.md) |
| **v2.0 Pivot** | Single-Config IMDb 33 Tabular Features (Drop Multi-Source & Ablation) | `Superseded` | `2026-12-08` | [expired/docs_v2/SRS.md](../../expired/docs_v2/SRS.md) |
| **v3.0 Sync** | IMDb 38 Tabular + 2 Raw Text Features aligned 1-to-1 with Frozen Jina v5 Nano × TabM | `Accepted` | `2026-12-09` | [docs/SRS.md](../SRS.md), [docs/feature_description.md](../feature_description.md) |

## Intentional Removals (Delete-Zone)

Các tệp/module dưới đây đã bị loại bỏ có chủ đích và lưu trữ tại [expired/](../../expired/README.md) — **không tạo lại** nếu không có ADR mới được duyệt:

| Removed Path / Concept | Reason | Active Replacement |
| :--- | :--- | :--- |
| `ingestion/{wikidata*,wikipedia,tmdb,imdb_akas,batch_runner,pipeline}.py` | Bỏ đa nguồn & Ablation từ v2.0 để giữ 100% độ phủ đồng nhất trên IMDb | `src/movierating/ingestion/{imdb_tsv,ondemand,snapshot_job}.py` |
| `preparation/{akas_features,matching,text_features,wikidata_extended_features}.py` | Không dùng Wikipedia/Wikidata/Plot PCA trong pipeline IMDb-only | `src/movierating/preparation/transformer.py` (`movie_text` raw cho Jina) |
| Legacy Budget/FX & `normalize_title()` trong `cleaners.py` | 0 caller trong `src/` sau khi bỏ Wikidata/Wikipedia matching | [expired/src/movierating/preparation/cleaners.py](../../expired/src/movierating/preparation/cleaners.py) |
| `modeling/{ablation,tune}.py`, `train_lgbm_baseline`, `train_random_forest_baseline` | TV3 chuyển sang Frozen Jina v5 Nano × TabM (không fine-tune encoder, không Optuna hàng loạt) | `src/movierating/modeling/{eda,preprocessing,embeddings,baselines,train,inference}.py` |
