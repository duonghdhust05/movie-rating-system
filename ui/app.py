"""3-tab Streamlit Web UI for the End-to-End IMDb Movie Rating Prediction demo (Owner: TV5)."""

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
    "Within interval": "background-color: #166534; color: #ffffff",
    "Outside interval": "background-color: #991b1b; color: #ffffff",
}

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "Manual input": {"imdb_id": "", "title": "", "release_year": 2026},
    "Demo 1 — Experienced director movie (Oppenheimer)": {
        "imdb_id": "tt15398776",
        "title": "Oppenheimer",
        "release_year": 2023,
    },
    "Demo 2 — New movie / Pre-release prediction 2026": {
        "imdb_id": "",
        "title": "Dune: Part Three",
        "release_year": 2026,
    },
    "Demo 3 — 404 error test (Movie not found)": {
        "imdb_id": "tt99999999",
        "title": "",
        "release_year": 2026,
    },
}


def show_prediction(data: dict[str, Any]) -> None:
    interval = data["confidence_interval"]
    st.metric(data["title"], f"{data['predicted_rating']:.2f} / 10")
    st.write(
        f"{interval['coverage']:.0%} prediction interval: "
        f"{interval['lower']:.2f}–{interval['upper']:.2f}"
    )
    st.caption(
        f"As-of: {data['as_of_date']} · Source: {data['data_source']} · "
        f"Model: {data['model_version']}"
    )
    for warning in data.get("warnings", []):
        st.warning(warning)

    st.markdown("#### Key Factors (SHAP)")
    if not data.get("top_factors"):
        st.info("No explanation is available for this prediction yet.")
        return
    factors = pd.DataFrame(data["top_factors"])
    factors["shap_impact"] = pd.to_numeric(factors["shap_impact"], errors="coerce").fillna(0.0)
    factors = factors.loc[factors["shap_impact"].abs().nlargest(5).index].copy()
    factors["direction"] = factors["shap_impact"].map(
        lambda impact: "Positive" if impact > 0 else "Negative" if impact < 0 else "Neutral"
    )
    chart = (
        alt.Chart(factors)
        .mark_bar()
        .encode(
            x=alt.X(
                "shap_impact:Q",
                title="Impact on predicted rating",
                scale=alt.Scale(zero=True),
            ),
            y=alt.Y("feature:N", sort=factors["feature"].tolist(), title=None),
            color=alt.Color(
                "direction:N",
                title=None,
                scale=alt.Scale(
                    domain=["Positive", "Negative", "Neutral"],
                    range=["#16803c", "#c63535", "#68727d"],
                ),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("value:N", title="Value"),
                alt.Tooltip("shap_impact:Q", title="Impact", format="+.3f"),
            ],
        )
        .properties(height=max(110, 32 * len(factors)))
    )
    st.altair_chart(chart, width="stretch")


def collect_analytics_images(reports_dir: Path = REPORTS_DIR) -> list[tuple[str, Path]]:
    """Collect standard analytics report charts (TV2 Cohort Audit, TV3 EDA, TV4 Global SHAP)."""
    images: list[tuple[str, Path]] = []
    cohort_chart = reports_dir / "cohort_threshold_audit.png"
    if cohort_chart.is_file():
        images.append(("Cohort Threshold Audit (MIN_NUM_VOTES = 100 — TV2)", cohort_chart))
    for img in sorted(reports_dir.glob("eda_*.png")):
        images.append((img.stem.removeprefix("eda_").replace("_", " "), img))
    shap_chart = reports_dir / "shap_summary.png"
    if shap_chart.is_file():
        images.append(("Global SHAP Explanation on Test 2025 (TV4)", shap_chart))
    return images


def show_analytics() -> None:
    images = collect_analytics_images(REPORTS_DIR)
    reports = [
        ("Model Comparison (IMDb Features — TV3)", REPORTS_DIR / "model_comparison.csv"),
        (
            "Rating Stability Audit by numVotes (TV2)",
            REPORTS_DIR / "cohort_threshold_audit.csv",
        ),
        (
            "Label Quality vs. Temporal Split Coverage Trade-off (TV2)",
            REPORTS_DIR / "cohort_threshold_tradeoff.csv",
        ),
    ]
    if not images and not any(path.is_file() for _, path in reports):
        st.info(
            "No analytics reports available yet. Charts and tables will appear once TV2/TV3 "
            "export their reports."
        )
        return

    for caption, image in images:
        st.image(str(image), caption=caption)
    for label, path in reports:
        st.markdown(f"#### {label}")
        if not path.is_file():
            st.caption("Report not available yet.")
            continue
        try:
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
        except (OSError, ValueError) as exc:
            st.error(f"Could not read {path.name}: {exc}")


def coverage_status(row: Any) -> str:
    actual = row.get("actual_rating")
    lower, upper = row.get("ci_lower"), row.get("ci_upper")
    if pd.isna(actual):
        return "No actual rating yet"
    if pd.isna(lower) or pd.isna(upper):
        return "No prediction interval"
    return "Within interval" if lower <= actual <= upper else "Outside interval"


def summarize_tracking_metrics(history: pd.DataFrame) -> dict[str, Any]:
    """Compute 4 KPIs for the Live Tracking tab (total, with actual, coverage %, live MAE)."""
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
    valid_ci = statuses.isin(["Within interval", "Outside interval"])
    coverage_pct = (
        round(float((statuses.loc[valid_ci] == "Within interval").mean() * 100.0), 1)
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
    st.subheader("Predict IMDb Rating for a New Movie")
    preset_name = st.selectbox("Quick demo preset (optional)", list(DEMO_PRESETS.keys()))
    preset = DEMO_PRESETS[preset_name]

    with st.form("predict_movie"):
        st.caption("Enter an IMDb ID or a movie title.")
        col1, col2, col3 = st.columns(3)
        with col1:
            imdb_id = st.text_input("IMDb ID", value=preset["imdb_id"], placeholder="tt15398776")
        with col2:
            title = st.text_input("Movie Title", value=preset["title"], placeholder="Oppenheimer")
        with col3:
            release_year = st.number_input(
                "Release Year",
                min_value=2015,
                max_value=2030,
                value=int(preset["release_year"]),
            )
        custom_asof_date = st.date_input("As-of Date (optional)", value=None)
        submitted = st.form_submit_button("Predict Rating", type="primary")

    if submitted and not (imdb_id.strip() or title.strip()):
        st.warning("Please enter an IMDb ID or a movie title to predict.")
    elif submitted:
        payload = {
            "imdb_id": imdb_id.strip() or None,
            "title": title.strip() or None,
            "release_year": int(release_year),
            "as_of_date": custom_asof_date.isoformat() if custom_asof_date else None,
        }
        with st.spinner("Fetching prediction..."):
            try:
                resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=30.0)
                if resp.status_code == 200:
                    show_prediction(resp.json())
                elif resp.status_code == 404:
                    st.error("Movie not found. Check the IMDb ID or movie title and try again.")
                elif resp.status_code == 422:
                    st.error("Invalid prediction input. Please review the entered fields.")
                elif resp.status_code == 503:
                    st.warning("Prediction service is not ready yet (Production model not loaded).")
                else:
                    st.error(f"Failed to get prediction (HTTP {resp.status_code}). Please retry.")
            except httpx.RequestError:
                st.error(f"Could not connect to the API at {API_BASE_URL}. Please check FastAPI.")
            except (ValueError, KeyError) as exc:
                st.error(f"API response did not match the expected format: {exc}")


def _render_tracking_tab() -> None:
    st.subheader("Predicted vs. Actual IMDb Ratings")
    try:
        hist_resp = httpx.get(f"{API_BASE_URL}/predictions/history", timeout=10.0)
        hist_resp.raise_for_status()
        history_payload = hist_resp.json()
    except httpx.RequestError:
        st.info("Start FastAPI to view prediction history.")
    except httpx.HTTPStatusError as exc:
        st.error(f"Failed to load prediction history (HTTP {exc.response.status_code}).")
    except ValueError as exc:
        st.error(f"History response from API is not valid JSON: {exc}")
    else:
        history = pd.DataFrame(history_payload)
        if history.empty:
            st.info("No predictions in history yet.")
            return

        kpis = summarize_tracking_metrics(history)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Predictions", str(kpis["total"]))
        c2.metric("With Actual Rating", str(kpis["with_actual"]))
        c3.metric(
            "Empirical Coverage (80%)",
            f"{kpis['coverage_pct']:.1f}%" if kpis["coverage_pct"] is not None else "—",
        )
        c4.metric(
            "Live MAE",
            f"{kpis['live_mae']:.3f}" if kpis["live_mae"] is not None else "—",
        )

        status = "Interval Status"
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
        st.subheader("Movie Data Analytics (2015–2025)")
        show_analytics()
    with tab_tracking:
        _render_tracking_tab()


if __name__ == "__main__":
    main()
