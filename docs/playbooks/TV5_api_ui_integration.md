# Playbook TV5 — Backend API, Web UI & System Integration

> **Tài liệu gốc:** [00_MASTER_GUIDE_AND_PRE_WAVE0.md](./00_MASTER_GUIDE_AND_PRE_WAVE0.md) | **Đặc tả yêu cầu:** [SRS.md §4.5 & §5](../SRS.md) | **Mô tả 33 Features:** [feature_description.md](../feature_description.md)
> **Nhánh Git gợi ý:** `feat/tv5-api-ui-integration`
> **Thư mục sở hữu:** [src/movierating/serving/](../../src/movierating/serving/), [ui/app.py](../../ui/app.py), [Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml)
>
> **Cập nhật phạm vi chính thức (2026-12-08 — Kế hoạch 1-Config IMDb 33 Features):**
> API & UI phục vụ trực tiếp pipeline 33 features IMDb sạch (`fetch_movie_ondemand()` từ DuckDB + `FeatureTransformer.transform_single_movie()` 33 cột + model Production từ MLflow của TV3/TV4). Các phiên bản kế hoạch đa nguồn cũ đã được lưu trữ tại `expired/`.

---

## 1. High-Level — Vai trò & Tầm quan trọng của bạn

Bạn là **kiến trúc sư sản phẩm cuối (System Integrator)**. Nếu TV1–TV4 làm ra kho dữ liệu và bộ não AI cực tốt nhưng chỉ nằm trong terminal/script, dự án vẫn chưa phải là một sản phẩm hoàn chỉnh. Bạn biến toàn bộ nỗ lực của cả 4 người kia thành **một Web App + REST API chạy thật**, cho phép gõ tên 1 bộ phim mới bất kỳ và xem kết quả trực tiếp.

- **Bạn nhận từ ai:**
  - Từ **TV1:** hàm `fetch_movie_ondemand()` (lấy dữ liệu 1 phim mới trong `< 15s`).
  - Từ **TV2:** class `FeatureTransformer.transform_single_movie()` (biến 1 phim thô thành vector `X`).
  - Từ **TV4:** model `Production` trên MLflow + `explain_single()` (SHAP) + `predict_with_interval()` (Conformal Prediction).
- **Bạn giao cho ai:** Giao toàn bộ **hệ thống đóng gói bằng `docker compose up`** + giao diện demo live cho cả nhóm bảo vệ trước hội đồng.
- **Tại sao bạn KHÔNG phải đợi TV1–TV4 xong mới bắt đầu?** Khung [src/movierating/serving/api.py](../../src/movierating/serving/api.py), `MockPredictionService` trong [service.py](../../src/movierating/serving/service.py) và [ui/app.py](../../ui/app.py) **đã được tạo sẵn và chạy được ngay với `USE_MOCK=true`** ngay từ Day 0!

---

## 2. Kiến thức chuyên môn cốt lõi (Zero-to-One)

1. **REST API & FastAPI:** FastAPI là framework Python cực kỳ phổ biến để tạo API. Bạn định nghĩa đường dẫn (`POST /predict`), khai báo khuôn mẫu dữ liệu đầu vào/đầu ra bằng **Pydantic** ([schemas.py](../../src/movierating/schemas.py)), và FastAPI tự động sinh trang tài liệu thử nghiệm tại `http://localhost:8000/docs` (Swagger UI).
2. **Mocking & Dependency Injection (Bí quyết không bao giờ phải ngồi chờ):**
   - Trong [service.py](../../src/movierating/serving/service.py) có lớp giao diện `PredictionService` và hai bản cài đặt: `MockPredictionService` (chạy sẵn ở Wave 1) và `RealPredictionService` (nối code thật ở Wave 2).
   - Giao diện Streamlit chỉ nói chuyện với `POST /predict`, không quan tâm bên dưới là Mock hay Model thật. Khi TV1, TV2, TV4 bàn giao ở Wave 2, bạn chỉ cần viết `RealPredictionService` và đổi `USE_MOCK=false` trong `.env`.
3. **Streamlit (MVP Web UI):** Là thư viện Python cho phép tạo Web Dashboard đẹp, có ô nhập liệu, biểu đồ tương tác, bảng lịch sử mà **không cần viết HTML/CSS/JS phức tạp** — cực phù hợp cho team Data Science.
4. **Docker & Docker Compose:** Đóng gói toàn bộ môi trường (Python 3.12, thư viện, FastAPI, Streamlit, MLflow, Postgres) vào các container chuẩn. Nhờ `docker-compose.yml`, bất kỳ máy nào chỉ cần gõ `docker compose up` là hệ thống tự chạy, không gặp lỗi *"máy em chạy được mà máy anh lỗi"*.

---

## 3. Bắt đầu ngay TRƯỚC buổi họp Wave 0 (Pre-Wave-0 Self-Start)

Vì khung Mock API + UI + Tests đã có sẵn trong repo, bạn có thể làm **4 việc này ngay hôm nay**:

1. **Chạy thử `uv run pytest tests/contracts/test_api_contracts.py -v`:** Toàn bộ test contract (`GET /health`, `POST /predict`, `422` validation, `GET /predictions/history`) phải **xanh ngay lập tức**.
2. **Chạy thử server local trong 2 terminal:**
   ```bash
   uv run uvicorn movierating.serving.api:app --reload --port 8000
   uv run streamlit run ui/app.py
   ```
   Mở `http://localhost:8501` và thử bấm nút *Predict Rating* xem kết quả Mock trả về.
3. **Nâng cấp giao diện [ui/app.py](../../ui/app.py):** Vẽ thêm biểu đồ thanh ngang cho `top_factors` (màu xanh cho tác động `+`, màu đỏ cho tác động `-`) thay cho bảng thô hiện tại.
4. **Viết thêm test `test_predict_handles_movie_not_found`** vào [tests/contracts/test_api_contracts.py](../../tests/contracts/test_api_contracts.py) để kiểm tra API trả HTTP `404` khi `MovieNotFoundError` xảy ra.

---

## 4. Low-Level Step-by-Step Guide (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Wave 3)

### Wave 1 — Hoàn thiện API & UI trên Mock Contract

- **Bước 1.1: Hoàn thiện UI 3 Tab ([ui/app.py](../../ui/app.py))**
  - *Tab 1 — Predict New Movie:* Hiển thị thẻ điểm dự đoán, khoảng tin cậy 80%, cảnh báo `warnings`, và biểu đồ thanh ngang Top 5 SHAP factors.
  - *Tab 2 — Analytics (2015–2025):* Tự động quét và hiển thị các ảnh `docs/reports/eda_*.png` + bảng `model_comparison.csv` / `ablation_study.csv` do TV3 xuất ra.
  - *Tab 3 — Live Tracking:* Đọc dữ liệu từ `GET /predictions/history`, tô màu các phim có điểm thật nằm trong `confidence_interval`.

### Wave 2 — Tích hợp End-to-End Thật (Nối TV1 + TV2 + TV4)

- **Bước 2.1: Cài đặt `RealPredictionService` ([src/movierating/serving/service.py](../../src/movierating/serving/service.py))**
  - Khi nhận `PredictRequest`, thực hiện tuần tự 5 bước (có logging thời gian từng bước):
    1. **Lấy dữ liệu thô (TV1):** Gọi `fetch_movie_ondemand(req.imdb_id, req.title, req.release_year)`. Nếu không tìm thấy $\rightarrow$ để `MovieNotFoundError` truyền ra (FastAPI đã tự bắt thành HTTP `404`).
    2. **Biến đổi feature (TV2):** Gọi `feature_transformer.transform_single_movie(raw_movie, db_conn)`. Nếu thiếu trường quan trọng (như `budget` hoặc đạo diễn mới), thêm cảnh báo vào mảng `warnings` (ví dụ `"Budget missing: uncertainty may be higher"`).
    3. **Dự đoán & Khoảng tin cậy (TV4):** Load model `Production` từ MLflow + gọi `predict_with_interval()`.
    4. **Giải thích (TV4):** Gọi `explain_single()` lấy Top 5 SHAP factors.
    5. **Lưu vết hệ thống:** Ghi 1 dòng vào bảng `predictions` trong DB rồi trả `PredictResponse`.
  - Triển khai `get_history(limit)` đọc từ bảng `predictions` (join với `rating_snapshots` mới nhất nếu có điểm thật).

- **Bước 2.2: Xử lý lỗi, Truyền tải minh bạch & Hỗ trợ linh hoạt Wave 0**
  - Bọc xử lý ngoại lệ ở tầng API để không bao giờ văng lỗi `500 Internal Server Error` trần trụi ra màn hình demo.
  - **Hiển thị minh bạch nguồn dữ liệu & mốc `as_of_date`:** Trả đúng `as_of_date` (hỗ trợ cả truy vấn đúng ngày chiếu `t₀ = 0` và truy vấn phim sắp chiếu `T-7` cho TV4 chạy Prospective Eval) và điền rõ `data_source` trong `PredictResponse` (ví dụ `"ondemand_wikidata_imdb"`, hoặc `"ondemand_tmdb_fallback"` nếu TV1 bật fallback TMDB ở Wave 2/3) — giữ nguyên **Prediction API Contract** không thay đổi cấu trúc JSON.

### Wave 3 — Docker Compose, CI/CD & Kịch bản Demo Live

- **Bước 3.1: Hoàn thiện Docker ([Dockerfile](../../Dockerfile), [docker-compose.yml](../../docker-compose.yml))**
  - Bổ sung service `postgres` (hoặc giữ DuckDB volume mount nếu nhóm chốt ở Wave 0), truyền biến môi trường tùy chọn (ví dụ `TMDB_API_KEY=${TMDB_API_KEY:-}` nếu TV1 bật fallback ở Wave 2/3) và kiểm tra `docker compose up --build` chạy thông suốt cả `mlflow`, `api`, `ui`.

- **Bước 3.2: Kiểm tra GitHub Actions CI ([.github/workflows/ci.yml](../../.github/workflows/ci.yml))**
  - Đảm bảo CI chạy `uv sync` $\rightarrow$ `uv run ruff check .` $\rightarrow$ `uv run pytest -v` xanh trên mọi Pull Request của 5 thành viên.

- **Bước 3.3: Chuẩn bị Kịch bản Demo trước Hội đồng**
  - Chọn sẵn 3 phim test dự phòng: (1) phim đã có trong DB để show tốc độ `< 0.5s`, (2) phim mới ra mắt chưa có trong DB để show `on-demand fetch` trong `< 15s`, và (3) phim thiếu budget để show cảnh báo uncertainty + Conformal interval rộng hơn.

---

> **Cập nhật bàn giao mới nhất từ TV1 & TV2 (2026-12-05 — ADR-0001):**
> - `FeatureTransformer` đã hỗ trợ gắn plugin sạch qua `extra_blocks=[WikidataExtendedFeatureBlock.from_db(conn), ImdbAkasFeatureBlock.from_db(conn)]`, đạt độ lệch train-serving `6.94e-17` trên dữ liệu thật (*Gladiator II*).
> - **Lưu ý hiệu năng khi tích hợp `RealPredictionService` (Wave 2/3):** `transform_single_movie()` hiện mất `~1.35s` do đọc/quét `models/people_history_latest.parquet` chưa đánh index; khi khởi động FastAPI, nên nạp trước bảng này thành dict tra cứu theo `nconst` trong RAM để hạ latency xuống `< 60ms`.
> - CI ([.github/workflows/ci.yml](../../.github/workflows/ci.yml)) đã nâng lên **3-Tier Pipeline Gate**: `ruff check .` + `ruff format --check` -> `pytest tests/unit/ tests/contracts/` -> `pytest tests/ml_invariants/`.

---

## 5. TDD Plan (3-Tier Pipeline Gate)

File [tests/contracts/test_api_contracts.py](../../tests/contracts/test_api_contracts.py) đã có sẵn bộ test API contract chạy xanh ngay với `USE_MOCK=true`. Khi chuyển sang Wave 2 (`RealPredictionService`), hãy bổ sung test mock service ném `MovieNotFoundError`:

| ID | Tên Test | Đầu vào giả lập | Kết quả kỳ vọng |
| :--- | :--- | :--- | :--- |
| `T5.1` | `test_health_endpoint` | `GET /health` | Status `200`, JSON có `"status": "ok"`. |
| `T5.2` | `test_predict_valid_request_matches_contract` | `POST /predict` với `{"imdb_id": "tt15398776"}` | Status `200`, đầy đủ khóa `predicted_rating`, `confidence_interval`, `top_factors`, `model_version`. |
| `T5.3` | `test_predict_rejects_empty_payload` | `POST /predict` với `{}` | Status `422 Unprocessable Entity` (Pydantic chặn). |
| `T5.4` | `test_predictions_history_endpoint` | `GET /predictions/history` | Status `200`, trả về list các dự đoán. |
| `T5.5` | `test_predict_handles_movie_not_found` *(TV5 bổ sung)* | Mock `_service.predict` ném `MovieNotFoundError` | Status `404` với JSON `{"detail": "..."}` rõ ràng. |

Chạy kiểm tra: `uv run pytest tests/contracts/test_api_contracts.py -v`

---

## 6. Expected Output & Definition of Done (DoD)

| Giai đoạn | Đầu ra cụ thể | Người nghiệm thu |
| :--- | :--- | :--- |
| **Pre-Wave-0** | `test_api.py` xanh 100%, `uvicorn` + `streamlit` chạy thử thành công | Cả nhóm |
| **Wave 1** | Swagger `/docs` và 3 tab Streamlit hoàn chỉnh giao diện bằng dữ liệu mock | Cả nhóm |
| **Wave 2** | Nối thật End-to-End: nhập 1 phim mới $\rightarrow$ TV1 fetch $\rightarrow$ TV2 transform $\rightarrow$ TV4 predict+SHAP $\rightarrow$ lưu bảng `predictions` | TV1, TV2, TV4 |
| **Wave 3** | `docker compose up` chạy sạch toàn hệ thống + GitHub Actions CI xanh 100% | Hội đồng & Nhóm |

---

## 7. Kịch bản bảo vệ (Q&A Defense Cheat-Sheet)

1. **Hội đồng hỏi:** *"Hệ thống của bạn khác gì một bài phân tích dữ liệu chạy offline trên Jupyter Notebook?"*
   - **Trả lời:** Toàn bộ logic được tách thành các module độc lập, lưu trữ bằng DB có bảng `predictions` và `rating_snapshots`, giao tiếp qua FastAPI có Pydantic schema validation, phục vụ người dùng qua Web UI, và đóng gói bằng Docker Compose để chạy chỉ với 1 lệnh.
2. **Hội đồng hỏi:** *"Khi người dùng nhập một bộ phim mới tinh chưa có trong tập dữ liệu huấn luyện, hệ thống xử lý thế nào?"*
   - **Trả lời:** API tự động kích hoạt luồng on-demand: gọi `fetch_movie_ondemand()` lấy thông tin từ Wikidata/Wikipedia, chạy qua đúng `FeatureTransformer` như lúc train để tra lịch sử đạo diễn/diễn viên trong DB, dự đoán bằng model `Production` từ MLflow, hiển thị SHAP + Conformal interval và lưu lại vào bảng `predictions`.
3. **Hội đồng hỏi:** *"Nếu mạng chậm hoặc phim mới thiếu thông tin ngân sách thì Web UI có bị treo hay crash không?"*
   - **Trả lời:** Không, crawler có timeout chặt và retry giới hạn; nếu thiếu một số trường như `budget`, LightGBM vẫn dự đoán được nhờ xử lý giá trị thiếu tự nhiên, đồng thời API gắn cảnh báo vào `warnings` để hiển thị minh bạch trên UI.
4. **Hội đồng hỏi:** *"Làm sao bạn code API và UI song song được khi nhóm Data còn chưa crawl xong dữ liệu?"*
   - **Trả lời:** Nhóm chốt **API Contract** và **Feature Contract** ngay từ đầu; tôi phát triển trước trên chế độ `USE_MOCK=true` và bộ test `TestClient`, nên khi các thành viên khác xong module thật chỉ mất vài giờ để ghép nối.
