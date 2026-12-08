# Playbook & WBS TV5 — Backend API, Web UI & System Integration

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả SRS v2.0:** [SRS.md §4.5 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md)  
> **Nhánh Git:** `feat/tv5-api-ui-integration` *(PR #6 sẵn sàng merge Wave 1)*  
> **Thư mục sở hữu:** [src/movierating/serving/](../../src/movierating/serving/), [ui/app.py](../../ui/app.py), [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml), [.github/workflows/ci.yml](../../.github/workflows/ci.yml)  
> **Phạm vi v2.0 (2026-12-08):** Phục vụ trực tiếp pipeline 1-config **33 features IMDb sạch** (`TV1.fetch_movie_ondemand` DuckDB → `TV2.FeatureTransformer.transform_single_movie` → `TV4` MLflow `Production` + Conformal 80% + SHAP Top-5).

---

## 1. Vai trò & Ranh giới Bàn giao

Bạn là **Backend, Frontend & Integration Engineer**:
- **Nhận từ ai:**
  - **TV1:** `fetch_movie_ondemand()` ([ondemand.py](../../src/movierating/ingestion/ondemand.py)) tra cứu phim từ DuckDB (`MovieNotFoundError` → HTTP `404`).
  - **TV2:** `FeatureTransformer.load_artifacts()` & `transform_single_movie()` ([transformer.py](../../src/movierating/preparation/transformer.py)) dùng chỉ mục RAM `PeopleHistoryIndex` (`< 60 ms`), kèm bộ báo cáo `cohort_threshold_audit.*` cho Tab 2 UI.
  - **TV3 & TV4:** `eda_*.png`, `model_comparison.csv`, `shap_summary.png`, model `Production` trên MLflow Registry, `predict_with_interval()`, `explain_single()`.
- **Bàn giao cho cả nhóm:** Hệ thống End-to-End chạy bằng 1 lệnh `docker compose up --build`, giao diện demo 3 tab mượt mà và GitHub Actions CI 3 tầng xanh 100%.

---

## 2. WBS Chi tiết & Ánh xạ Yêu cầu SRS v2.0

| Mã WBS | Gói công việc chi tiết | Ánh xạ SRS (`FR` / `NFR`) | File & Hàm thực thi | Tiêu chí Nghiệm thu (DoD) | Phụ thuộc / Handoff | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`W5.1`** | **FastAPI Prediction Contract (`/health`, `/predict`, `/predictions/history`):** Kiểm định đầu vào Pydantic v2 (`422`), ánh xạ `MovieNotFoundError` sang `404` rõ ràng (cả `title` & `imdb_id`), không trả `500` trần. | `FR-SV-01`, `NFR-RL-02`, `NFR-SC-01` | [api.py](../../src/movierating/serving/api.py), [test_api_contracts.py](../../tests/contracts/test_api_contracts.py) | `test_api_contracts.py` xanh 100% (bao gồm `200`, `404` theo ID/title, `422`). | Độc lập (Mock Mode) | `Verified` |
| **`W5.2`** | **Streamlit Web UI 3 Tab (Wave 1 Mock — Đồng bộ 33 Features):** Tab 1 *Predict New Movie* (form + CI 80% + Altair SHAP + JSON error guard + `width="stretch"` cho Streamlit 1.68); Tab 2 *Analytics* hiển thị `cohort_threshold_audit.*` (TV2), `eda_*.png` & `model_comparison.csv` (TV3), `shap_summary.png` (TV4); Tab 3 *Live Tracking* tô màu `Trong khoảng` / `Ngoài khoảng`; bọc `main()` + unit test `coverage_status()`; cập nhật `MockPredictionService` dùng đúng 33 features & lưu history demo. | `FR-SV-03`, `NFR-RL-02`, `NFR-MT-01` | [ui/app.py](../../ui/app.py), [service.py](../../src/movierating/serving/service.py), [pyproject.toml](../../pyproject.toml) | PR #6 (`feat/tv5-api-ui-integration`) xanh `ruff check src tests ui` và `pytest` (`97 passed, 4 xfailed`); không còn cảnh báo deprecated trên Streamlit 1.68. | Merge PR #6 vào `main` | `PR #6 Ready` |
| **`W5.3`** | **`RealPredictionService` End-to-End (`USE_MOCK=false`) & Startup Caching:** Nạp 1 lần lúc startup FastAPI: `FeatureTransformer.load_artifacts()` (`PeopleHistoryIndex`), MLflow `Production` model, Conformal calibrator, SHAP explainer (`NFR-PF-03`). Chuỗi 5 bước trong `predict()`: (1) `TV1.fetch_movie_ondemand`, (2) `TV2.transform_single_movie` + gắn `warnings` khi `is_debut_director == 1` hoặc `runtime_minutes` bị thiếu, (3) `TV4.predict_with_interval`, (4) `TV4.explain_single` Top-5, (5) ghi bảng `predictions` + log latency (`fetch_ms`, `transform_ms`, `infer_shap_ms`). Triển khai `get_history(limit)` join `rating_snapshots` mới nhất. | `FR-SV-02`, `NFR-ML-06`, `NFR-PF-01`, `NFR-PF-03`, `NFR-RL-02`, `NFR-OB-01` | [service.py](../../src/movierating/serving/service.py), [api.py](../../src/movierating/serving/api.py) | `POST /predict` p95 `<= 500 ms`; integration test E2E xanh trên 3 kịch bản (đạo diễn veteran, đạo diễn debut có `warnings`, phim không tồn tại `404`); lưu/đọc đúng bảng `predictions`. | Chờ Gate 2B (TV3 + TV4) | `Planned (Wave 2/3)` |
| **`W5.4`** | **Docker Compose, 3-Tier CI & Kịch bản Demo Live:** Hoàn thiện `Dockerfile` & `docker-compose.yml` (`mlflow`, `api`, `ui`, volume mount `data/` & `models/`), kiểm tra tổng RAM `<= 2 GB` (`NFR-PF-03`), đảm bảo `.github/workflows/ci.yml` xanh 100% (`0` `xfail`, `0` `skip`), chuẩn bị sẵn 3 kịch bản phim demo trước hội đồng. | `FR-SV-04`, `NFR-MT-02`, `NFR-PO-01`, `NFR-PF-03` | [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml), [ci.yml](../../.github/workflows/ci.yml) | `docker compose up --build` chạy sạch 1 lệnh trên >= 2 máy khác nhau; `/health` trả `200`; UI gọi được API qua mạng nội bộ container. | Sau `W5.3` (Gate 3) | `In Progress (CI Done; Docker Wave 3)` |

---

## 3. Lệnh Chạy Thử & Kiểm định

```bash
# Chạy FastAPI & Streamlit local (Mock hoặc Production theo .env)
uv run uvicorn movierating.serving.api:app --reload --port 8000
uv run streamlit run ui/app.py

# Kiểm định lint & contract tests của TV5
uv run ruff check src/movierating/serving ui tests/contracts/test_api_contracts.py
uv run pytest tests/contracts/test_api_contracts.py -v
```

---

## 4. Kịch bản Bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Hệ thống của bạn khác gì một notebook chạy offline?"*
   - **Trả lời:** Logic tách module theo chuẩn gói Python, dữ liệu & lịch sử dự đoán lưu DuckDB, giao tiếp chuẩn qua FastAPI + Pydantic v2, hiển thị trực quan 3 tab trên Streamlit, tự động kiểm thử 3 tầng trên GitHub Actions CI và đóng gói chạy 1 lệnh qua Docker Compose.
2. **Hội đồng hỏi:** *"Tại sao độ trễ API dự đoán đạt dưới 500 ms mà không phải tính lại lịch sử đạo diễn từ hàng triệu dòng?"*
   - **Trả lời:** Khi FastAPI khởi động, hệ thống nạp sẵn `PeopleHistoryIndex` (từ `models/people_history_index.joblib`), model `Production` từ MLflow, Conformal calibrator và SHAP `TreeExplainer` vào RAM 1 lần duy nhất; mỗi request chỉ tra cứu `O(1)` (`< 5 ms`) và transform 33 cột số sạch (`< 60 ms`).
3. **Hội đồng hỏi:** *"Nếu người dùng nhập phim của đạo diễn mới hoặc thiếu thời lượng thì API có bị lỗi không?"*
   - **Trả lời:** Không — `FeatureTransformer` giữ `NaN` chuẩn kèm cờ `is_debut_director = 1`, mô hình GBDT xử lý `NaN` nguyên bản, đồng thời `RealPredictionService` gắn thông báo minh bạch vào `PredictResponse.warnings` để UI hiển thị cảnh báo kèm khoảng tin cậy 80%.
