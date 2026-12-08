"""Streamlit Web UI 3 tab phuc vu demo End-to-End 33 Features IMDb (Owner: TV5)."""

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

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "Tự nhập thủ công": {"imdb_id": "", "title": "", "release_year": 2026},
    "Demo 1 — Phim đạo diễn giàu kinh nghiệm (Oppenheimer)": {
        "imdb_id": "tt15398776",
        "title": "Oppenheimer",
        "release_year": 2023,
    },
    "Demo 2 — Phim mới / Dự đoán tiền phát hành 2026": {
        "imdb_id": "",
        "title": "Dune: Part Three",
        "release_year": 2026,
    },
    "Demo 3 — Kiểm thử lỗi 404 (Không tìm thấy phim)": {
        "imdb_id": "tt99999999",
        "title": "",
        "release_year": 2026,
    },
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


def collect_analytics_images(reports_dir: Path = REPORTS_DIR) -> list[tuple[str, Path]]:
    """Thu thap danh sach anh bao cao chuan (TV2 Cohort Audit, TV3 EDA, TV4 Global SHAP)."""
    images: list[tuple[str, Path]] = []
    cohort_chart = reports_dir / "cohort_threshold_audit.png"
    if cohort_chart.is_file():
        images.append(("Kiểm định ngưỡng lọc Cohort (MIN_NUM_VOTES = 100 — TV2)", cohort_chart))
    for img in sorted(reports_dir.glob("eda_*.png")):
        images.append((img.stem.removeprefix("eda_").replace("_", " "), img))
    shap_chart = reports_dir / "shap_summary.png"
    if shap_chart.is_file():
        images.append(("Giải thích toàn cục SHAP trên Test 2025 (TV4)", shap_chart))
    return images


def show_analytics() -> None:
    images = collect_analytics_images(REPORTS_DIR)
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


def summarize_tracking_metrics(history: pd.DataFrame) -> dict[str, Any]:
    """Tinh 4 chi so KPI cho Tab Live Tracking (tong du doan, co diem that, coverage, MAE)."""
    total = int(len(history))
    if total == 0 or "actual_rating" not in history.columns:
        return {"total": total, "with_actual": 0, "coverage_pct": None, "live_mae": None}

    actuals = pd.to_numeric(history["actual_rating"], errors="coerce")
    has_actual = actuals.notna()
    with_actual = int(has_actual.sum())
    if with_actual == 0:
        return {"total": total, "with_actual": 0, "coverage_pct": None, "live_mae": None}

    sub = history.loc[has_actual]
    statuses = sub.apply(coverage_status, axis=1)
    valid_ci = statuses.isin(["Trong khoảng", "Ngoài khoảng"])
    coverage_pct = (
        round(float((statuses.loc[valid_ci] == "Trong khoảng").mean() * 100.0), 1)
        if valid_ci.any()
        else None
    )

    live_mae = None
    if "y_hat" in sub.columns:
        preds = pd.to_numeric(sub["y_hat"], errors="coerce")
        valid_err = preds.notna() & actuals.loc[has_actual].notna()
        if valid_err.any():
            live_mae = round(
                float((preds.loc[valid_err] - actuals.loc[has_actual].loc[valid_err]).abs().mean()),
                3,
            )

    return {
        "total": total,
        "with_actual": with_actual,
        "coverage_pct": coverage_pct,
        "live_mae": live_mae,
    }


def _render_predict_tab() -> None:
    st.subheader("Dự đoán điểm IMDb cho phim mới")
    preset_name = st.selectbox("Chọn nhanh kịch bản Demo (tùy chọn)", list(DEMO_PRESETS.keys()))
    preset = DEMO_PRESETS[preset_name]

    with st.form("predict_movie"):
        st.caption("Nhập IMDb ID hoặc tên phim.")
        col1, col2, col3 = st.columns(3)
        with col1:
            imdb_id = st.text_input("IMDb ID", value=preset["imdb_id"], placeholder="tt15398776")
        with col2:
            title = st.text_input("Tên phim", value=preset["title"], placeholder="Oppenheimer")
        with col3:
            release_year = st.number_input(
                "Năm phát hành",
                min_value=2015,
                max_value=2030,
                value=int(preset["release_year"]),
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
                elif resp.status_code == 503:
                    st.warning("Dịch vụ dự đoán chưa sẵn sàng (chưa nạp model Production).")
                else:
                    st.error(f"Không lấy được dự đoán (HTTP {resp.status_code}). Hãy thử lại.")
            except httpx.RequestError:
                st.error(f"Không kết nối được với API tại {API_BASE_URL}. Hãy kiểm tra FastAPI.")
            except (ValueError, KeyError) as exc:
                st.error(f"Phản hồi từ API không đúng định dạng mong đợi: {exc}")


def _render_tracking_tab() -> None:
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
            return

        kpis = summarize_tracking_metrics(history)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng dự đoán", str(kpis["total"]))
        c2.metric("Đã có điểm thật", str(kpis["with_actual"]))
        c3.metric(
            "Empirical Coverage (80%)",
            f"{kpis['coverage_pct']:.1f}%" if kpis["coverage_pct"] is not None else "—",
        )
        c4.metric(
            "Live MAE",
            f"{kpis['live_mae']:.3f}" if kpis["live_mae"] is not None else "—",
        )

        status = "So với khoảng dự đoán"
        history[status] = history.apply(coverage_status, axis=1)
        styled = history.style.map(lambda value: COVERAGE_STYLES.get(value, ""), subset=[status])
        st.dataframe(styled, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Movie Rating Predictor (2026-2027)", layout="wide")
    st.title("Pre-Release Movie Rating Prediction System")

    tab_predict, tab_analytics, tab_tracking = st.tabs(
        ["Predict New Movie", "Analytics (2015-2025)", "Live Tracking"]
    )
    with tab_predict:
        _render_predict_tab()
    with tab_analytics:
        st.subheader("Phân tích dữ liệu phim 2015–2025")
        show_analytics()
    with tab_tracking:
        _render_tracking_tab()


if __name__ == "__main__":
    main()
