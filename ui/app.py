"""Streamlit Web UI 3 tab phuc vu demo End-to-End (Owner: TV5)."""

import os
from pathlib import Path
from typing import Any

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
REPORTS_DIR = Path(__file__).resolve().parents[1] / "docs" / "reports"

COVERAGE_STYLES = {
    "Trong khoảng": "background-color: #166534; color: #ffffff",
    "Ngoài khoảng": "background-color: #991b1b; color: #ffffff",
}


def show_prediction(data: dict[str, Any]) -> None:
    interval = data["confidence_interval"]
    st.metric(data["title"], f"{data['predicted_rating']:.2f} / 10")
    st.write(
        f"Khoảng dự đoán {interval['coverage']:.0%}: "
        f"{interval['lower']:.2f}–{interval['upper']:.2f}"
    )
    st.caption(
        f"As-of: {data['as_of_date']} · Nguồn: {data['data_source']} · "
        f"Model: {data['model_version']}"
    )
    for warning in data.get("warnings", []):
        st.warning(warning)

    st.markdown("#### Yếu tố ảnh hưởng (SHAP)")
    if not data.get("top_factors"):
        st.info("Chưa có giải thích cho dự đoán này.")
        return
    factors = pd.DataFrame(data["top_factors"])
    factors["shap_impact"] = pd.to_numeric(factors["shap_impact"], errors="coerce").fillna(0.0)
    factors = factors.loc[factors["shap_impact"].abs().nlargest(5).index].copy()
    factors["direction"] = factors["shap_impact"].map(
        lambda impact: "Tăng điểm" if impact > 0 else "Giảm điểm" if impact < 0 else "Trung tính"
    )
    chart = (
        alt.Chart(factors)
        .mark_bar()
        .encode(
            x=alt.X(
                "shap_impact:Q",
                title="Tác động lên điểm dự đoán",
                scale=alt.Scale(zero=True),
            ),
            y=alt.Y("feature:N", sort=factors["feature"].tolist(), title=None),
            color=alt.Color(
                "direction:N",
                title=None,
                scale=alt.Scale(
                    domain=["Tăng điểm", "Giảm điểm", "Trung tính"],
                    range=["#16803c", "#c63535", "#68727d"],
                ),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Yếu tố"),
                alt.Tooltip("value:N", title="Giá trị"),
                alt.Tooltip("shap_impact:Q", title="Tác động", format="+.3f"),
            ],
        )
        .properties(height=max(110, 32 * len(factors)))
    )
    st.altair_chart(chart, width="stretch")


def show_analytics() -> None:
    cohort_chart = REPORTS_DIR / "cohort_threshold_audit.png"
    eda_images = sorted(REPORTS_DIR.glob("eda_*.png"))
    images: list[tuple[str, Path]] = []
    if cohort_chart.is_file():
        images.append(
            ("Kiểm định ngưỡng lọc Cohort (MIN_NUM_VOTES = 100 — TV2)", cohort_chart)
        )
    for img in eda_images:
        images.append((img.stem.removeprefix("eda_").replace("_", " "), img))

    reports = [
        ("So sánh mô hình (33 IMDb Features — TV3)", REPORTS_DIR / "model_comparison.csv"),
        (
            "Kiểm định độ ổn định nhãn theo numVotes (TV2)",
            REPORTS_DIR / "cohort_threshold_audit.csv",
        ),
        (
            "Đánh đổi Chất lượng nhãn vs Độ phủ Temporal Split (TV2)",
            REPORTS_DIR / "cohort_threshold_tradeoff.csv",
        ),
    ]
    if not images and not any(path.is_file() for _, path in reports):
        st.info("Chưa có báo cáo phân tích. Biểu đồ và bảng sẽ xuất hiện khi TV2/TV3 xuất báo cáo.")
        return

    for caption, image in images:
        st.image(str(image), caption=caption)
    for label, path in reports:
        st.markdown(f"#### {label}")
        if not path.is_file():
            st.caption("Chưa có báo cáo.")
            continue
        try:
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
        except (OSError, ValueError) as exc:
            st.error(f"Không đọc được {path.name}: {exc}")


def coverage_status(row: Any) -> str:
    actual = row.get("actual_rating")
    lower, upper = row.get("ci_lower"), row.get("ci_upper")
    if pd.isna(actual):
        return "Chưa có điểm thật"
    if pd.isna(lower) or pd.isna(upper):
        return "Chưa có khoảng dự đoán"
    return "Trong khoảng" if lower <= actual <= upper else "Ngoài khoảng"


def main() -> None:
    st.set_page_config(page_title="Movie Rating Predictor (2026-2027)", layout="wide")
    st.title("Pre-Release Movie Rating Prediction System")

    tab_predict, tab_analytics, tab_tracking = st.tabs(
        ["Predict New Movie", "Analytics (2015-2025)", "Live Tracking"]
    )

    with tab_predict:
        st.subheader("Dự đoán điểm IMDb cho phim mới")
        with st.form("predict_movie"):
            st.caption("Nhập IMDb ID hoặc tên phim.")
            col1, col2, col3 = st.columns(3)
            with col1:
                imdb_id = st.text_input("IMDb ID", placeholder="tt15398776")
            with col2:
                title = st.text_input("Tên phim", placeholder="Oppenheimer")
            with col3:
                release_year = st.number_input(
                    "Năm phát hành", min_value=2015, max_value=2030, value=2026
                )
            custom_asof_date = st.date_input("Ngày chốt dữ liệu (tùy chọn)", value=None)
            submitted = st.form_submit_button("Predict Rating", type="primary")

        if submitted and not (imdb_id.strip() or title.strip()):
            st.warning("Hãy nhập IMDb ID hoặc tên phim để dự đoán.")
        elif submitted:
            payload = {
                "imdb_id": imdb_id.strip() or None,
                "title": title.strip() or None,
                "release_year": int(release_year),
                "as_of_date": custom_asof_date.isoformat() if custom_asof_date else None,
            }
            with st.spinner("Đang lấy kết quả dự đoán..."):
                try:
                    resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=30.0)
                    if resp.status_code == 200:
                        show_prediction(resp.json())
                    elif resp.status_code == 404:
                        st.error("Không tìm thấy phim. Kiểm tra IMDb ID hoặc tên phim và thử lại.")
                    elif resp.status_code == 422:
                        st.error("Dữ liệu dự đoán không hợp lệ. Kiểm tra các trường đã nhập.")
                    else:
                        st.error(
                            f"Không lấy được dự đoán (HTTP {resp.status_code}). Hãy thử lại."
                        )
                except httpx.RequestError:
                    st.error(
                        f"Không kết nối được với API tại {API_BASE_URL}. Hãy kiểm tra FastAPI."
                    )
                except (ValueError, KeyError) as exc:
                    st.error(f"Phản hồi từ API không đúng định dạng mong đợi: {exc}")

    with tab_analytics:
        st.subheader("Phân tích dữ liệu phim 2015–2025")
        show_analytics()

    with tab_tracking:
        st.subheader("Theo dõi điểm dự đoán và điểm IMDb thực tế")
        try:
            hist_resp = httpx.get(f"{API_BASE_URL}/predictions/history", timeout=10.0)
            hist_resp.raise_for_status()
            history_payload = hist_resp.json()
        except httpx.RequestError:
            st.info("Khởi chạy FastAPI để xem lịch sử dự đoán.")
        except httpx.HTTPStatusError as exc:
            st.error(f"Không tải được lịch sử dự đoán (HTTP {exc.response.status_code}).")
        except ValueError as exc:
            st.error(f"Dữ liệu lịch sử từ API không phải JSON hợp lệ: {exc}")
        else:
            history = pd.DataFrame(history_payload)
            if history.empty:
                st.info("Chưa có dự đoán trong lịch sử.")
            else:
                status = "So với khoảng dự đoán"
                history[status] = history.apply(coverage_status, axis=1)
                styled = history.style.map(
                    lambda value: COVERAGE_STYLES.get(value, ""), subset=[status]
                )
                st.dataframe(styled, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
