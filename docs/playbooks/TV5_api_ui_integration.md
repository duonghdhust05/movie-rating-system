# Playbook & WBS TV5 — Backend API, Web UI & System Integration (v3.0)

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v3.0:** [SRS.md §4.5 & §5](../SRS.md) | **Checklist bàn giao chốt Code Freeze:** [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md) | **Mô tả 45 cột:** [feature_description.md](../feature_description.md)  
> **Nhánh Git:** `feat/tv5-api-ui-integration`  
> **Thư mục sở hữu:** [src/movierating/serving/](../../src/movierating/serving/), [ui/app.py](../../ui/app.py), [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml), [.github/workflows/ci.yml](../../.github/workflows/ci.yml)  
> **Phạm vi v3.0 (2026-12-09):** Phục vụ end-to-end luồng **IMDb 38 Tabular + 2 Text → Frozen Jina v5 Nano × TabM** (`TV1.fetch_movie_ondemand` DuckDB → `TV2.FeatureTransformer.transform_single_movie` 40 cột → `IMDbRatingPredictorAdapter` nạp `models/IMDb_Model_Handover/` + `conformal_calibration.json` + Top-5 occlusion factors → `predictions`), giao diện Streamlit 3 tab tiếng Anh và triển khai 1 lệnh qua Docker Compose.

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **Backend, Frontend & Integration Engineer**:
- **Nhận từ ai:**
  - **TV1:** `fetch_movie_ondemand()` ([ondemand.py](../../src/movierating/ingestion/ondemand.py)) trả metadata + `director_nconsts`, `writer_nconsts`, `cast_nconsts`, `people_meta` từ `data/processed/movierating.duckdb`.
  - **TV2:** `FeatureTransformer.load_artifacts()` & `transform_single_movie()` ([transformer.py](../../src/movierating/preparation/transformer.py)) trả 1 dòng **40 cột** (`38 tabular + primary_title + movie_text`) dùng RAM `PeopleHistoryIndex`.
  - **TV3 & TV4:** Gói `models/IMDb_Model_Handover/` (`E02_Jina_TabM.pt`, `tabular_preprocessing.npz`, `text_preprocessing.npz`, `embedding_config.json`, `inference.py`), `conformal_calibration.json`, các biểu đồ `eda_*.png`, `model_comparison.csv`, `shap_summary.png`.
- **Bàn giao cho cả nhóm:** Hệ thống Production (`USE_MOCK=false`) chạy bằng 1 lệnh `docker compose up --build` trên ≥ 2 máy, giao diện demo 3 tab tiếng Anh mượt mà và GitHub Actions CI 3 tầng xanh 100% (`0 xfailed`).

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v3.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`W5.1`** | **FastAPI Prediction Contract (`/health`, `/predict`, `/predictions/history`):** Kiểm định Pydantic v2 (`422`), ánh xạ `MovieNotFoundError → 404` và `ServiceNotReadyError → 503`, tự động phát hiện `models/IMDb_Model_Handover/{E02_Jina_TabM,E01_TabM}.pt` khi `USE_MOCK=false`. | `FR-SV-01`, `NFR-RL-02`, `NFR-SC-01` | [api.py](../../src/movierating/serving/api.py), [test_api_contracts.py](../../tests/contracts/test_api_contracts.py) | `test_api_contracts.py` xanh 9/9. | `Verified` |
| **`W5.2`** | **Streamlit Web UI 3 Tab (100% tiếng Anh):** Tab 1 *Predict New Movie* (preset demo + CI 80% + Altair Key Factors), Tab 2 *Analytics (2015–2025)* (TV2 audit + TV3 EDA + `model_comparison.csv` + TV4 `shap_summary.png`), Tab 3 *Live Tracking* (4 KPI + tô màu `Within interval` / `Outside interval`). | `FR-SV-03`, `NFR-RL-02`, `NFR-MT-01` | [ui/app.py](../../ui/app.py) | `test_ui_coverage_status_and_tracking_helpers` xanh 100%; cần đồng bộ nốt chuỗi cảnh báo tiếng Anh ở `service.py` (`TV5-3`). | `Verified (UI)` |
| **`W5.3`** | **`RealPredictionService` + `IMDbRatingPredictorAdapter` & Startup Caching:** Nạp 1 lần lúc startup: `PeopleHistoryIndex`, checkpoint TabM, frozen Jina v5 Nano và `conformal_calibration.json`; tính Top-5 local occlusion factors trong 1 lần forward batch; lưu bảng `predictions` + log latency từng chặng. | `FR-SV-02`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-03`, `NFR-OB-01` | [service.py](../../src/movierating/serving/service.py), [test_real_service_e2e.py](../../tests/contracts/test_real_service_e2e.py) | `test_real_service_e2e.py` xanh 5/5; hoàn tất chạy thật khi đặt `IMDb_Model_Handover/` vào `models/`. | `Verified (Adapter)` / `Pending Real Weights` |
| **`W5.4`** | **Dependencies, Docker Compose (HF Cache + Healthcheck), 3-Tier CI & Live Demo:** Đồng bộ `tabm==0.0.3`, `peft>=0.15.2`, `matplotlib>=3.9` vào `pyproject.toml`/`uv.lock`; thống nhất `DATABASE_URL`; mount HF cache & tăng `start_period: 120s` trong `docker-compose.yml`; mở rộng `ruff format --check` trong `ci.yml`; test 4 kịch bản demo thật (`USE_MOCK=false`). | `FR-SV-04`, `NFR-MT-02`, `NFR-PO-01`, `NFR-PF-03` | [pyproject.toml](../../pyproject.toml), [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml), [ci.yml](../../.github/workflows/ci.yml) | Xem [HANDOVER_CHECKLIST_TV4_TV5.md](../HANDOVER_CHECKLIST_TV4_TV5.md) (`TV5-1..TV5-6`); `docker compose up --build` chạy sạch trên ≥ 2 máy. | `Next Priority` |

---

## 3. Lệnh Chạy Thử & Kiểm định

```bash
# Chạy FastAPI & Streamlit local (Mock hoặc Production theo .env)
uv run uvicorn movierating.serving.api:app --reload --port 8000
uv run streamlit run ui/app.py

# Chạy cụm đầy đủ bằng Docker Compose
docker compose up --build

# Kiểm định lint & contract tests của TV5
uv run ruff check src/movierating/serving ui tests/contracts/
uv run pytest tests/contracts/test_api_contracts.py tests/contracts/test_real_service_e2e.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Hệ thống của bạn khác gì một notebook chạy offline trên Colab?"*
   - **Trả lời:** Toàn bộ luồng từ tra cứu DuckDB → `FeatureTransformer` (40 cột, 0 skew với notebook) → `IMDbRatingPredictorAdapter` (TabM + Jina v5 Nano + Conformal 80% + Top-5 occlusion factors) → lưu bảng `predictions` được đóng gói thành FastAPI + Streamlit 3 tab + MLflow qua Docker Compose 1 lệnh và kiểm định tự động 3 tầng CI.
2. **Hội đồng hỏi:** *"Làm sao tránh việc mỗi request phải load lại model Jina v5 Nano hay quét lại lịch sử đạo diễn?"*
   - **Trả lời:** FastAPI dùng `lifespan` gọi `RealPredictionService.startup()` đúng **1 lần duy nhất khi khởi động** để nạp `PeopleHistoryIndex` (tra cứu O(1) `< 5 ms`), checkpoint TabM và frozen Jina encoder vào RAM; kết hợp volume cache HuggingFace trong Docker Compose để không tải lại weights khi restart.
3. **Hội đồng hỏi:** *"Nếu người dùng nhập phim mới năm 2026 của đạo diễn debut hoặc sai IMDb ID thì API phản hồi ra sao?"*
   - **Trả lời:** Sai ID/tên phim trả rõ HTTP `404`; thiếu dữ liệu đầu vào trả `422`; chưa nạp model trả `503` (fail-closed, không bao giờ lộ `500` trần). Với phim debut hoặc thiếu `runtime_minutes`, pipeline giữ `NaN` chuẩn + gắn cảnh báo minh bạch trong `PredictResponse.warnings` để UI hiển thị kèm khoảng tin cậy 80%.
