"""Streamlit Web UI 3 tab phuc vu demo End-to-End (Owner: TV5)."""

import os

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Movie Rating Predictor (2026-2027)", layout="wide")
st.title("Pre-Release Movie Rating Prediction System")

tab_predict, tab_analytics, tab_tracking = st.tabs(
    ["Predict New Movie", "Analytics (2015-2025)", "Live Tracking"]
)

with tab_predict:
    st.subheader("Du doan diem IMDb cho phim moi")
    col1, col2, col3 = st.columns(3)
    with col1:
        imdb_id = st.text_input("IMDb ID (tu chon)", placeholder="tt15398776")
    with col2:
        title = st.text_input("Ten phim", placeholder="Oppenheimer")
    with col3:
        release_year = st.number_input("Nam phat hanh", min_value=2015, max_value=2030, value=2026)

    use_custom_asof = st.checkbox(
        "Chon moc as-of tuy chon (vd T-7 cho Prospective Eval)",
        value=False,
    )
    custom_asof_date = st.date_input("Moc as-of date") if use_custom_asof else None

    if st.button("Predict Rating", type="primary"):
        payload = {
            "imdb_id": imdb_id.strip() or None,
            "title": title.strip() or None,
            "release_year": int(release_year),
            "as_of_date": custom_asof_date.isoformat() if custom_asof_date else None,
        }
        with st.spinner("Dang thu thap du lieu & du doan..."):
            try:
                resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=30.0)
                if resp.status_code == 200:
                    data = resp.json()
                    ci = data["confidence_interval"]
                    st.metric(
                        label=f"{data['title']} (as-of {data['as_of_date']})",
                        value=f"{data['predicted_rating']:.2f} / 10",
                        delta=(
                            f"CI {int(ci['coverage'] * 100)}%: "
                            f"[{ci['lower']:.2f}, {ci['upper']:.2f}]"
                        ),
                    )
                    st.caption(
                        f"Nguon du lieu: `{data['data_source']}` | "
                        f"Model: `{data['model_version']}`"
                    )
                    for warn in data.get("warnings", []):
                        st.warning(warn)
                    factors_df = pd.DataFrame(data["top_factors"])
                    st.write("**Top yeu to tac dong (SHAP):**")
                    st.dataframe(factors_df, use_container_width=True)
                else:
                    st.error(f"Loi {resp.status_code}: {resp.text}")
            except httpx.HTTPError as exc:
                st.error(f"Khong ket noi duoc toi API ({API_BASE_URL}): {exc}")

with tab_analytics:
    st.subheader("Phan tich du lieu phim 2015-2025 (TV3)")
    st.info(
        "TODO(TV5 + TV3): Hien thi cac bieu do PNG trong docs/reports/eda_*.png "
        "va bang Ablation."
    )

with tab_tracking:
    st.subheader("Prospective Live Tracking (TV4)")
    try:
        hist_resp = httpx.get(f"{API_BASE_URL}/predictions/history", timeout=10.0)
        if hist_resp.status_code == 200:
            st.dataframe(pd.DataFrame(hist_resp.json()), use_container_width=True)
    except httpx.HTTPError:
        st.info("Khoi chay FastAPI de xem lich su du doan.")
