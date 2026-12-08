"""Phan tich EDA chi tren tap train (2015-2023) va xuat bao cao PNG/CSV (Owner: TV3).

Dong bo voi Cells 9-18 cua `notebooks/IMDb_Rating_Jina_TabM.ipynb`.
Cac bieu do PNG dat ten theo mau `eda_*.png` de Tab 2 Streamlit (`ui/app.py`) tu dong hien thi.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from movierating.preparation.transformer import FEATURE_COLUMNS

_TEXT_FIELDS: tuple[str, ...] = (
    "Title",
    "Original title",
    "Genres",
    "Director",
    "Writer",
    "Cast",
)


def _select_train_slice(df: pd.DataFrame, *, train_only: bool) -> pd.DataFrame:
    if not train_only:
        return df.copy()
    if "split" in df.columns:
        return df.loc[df["split"] == "train"].copy()
    if "release_year" in df.columns:
        return df.loc[pd.to_numeric(df["release_year"], errors="coerce") <= 2023].copy()
    return df.copy()


def _save_target_distribution(
    train_df: pd.DataFrame,
    y: pd.Series,
    output_dir: Path,
) -> Path:
    out_path = output_dir / "eda_target_distribution.png"
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(y, bins=45, edgecolor="black", alpha=0.75)
    ax.axvline(float(y.mean()), linestyle="--", label=f"Mean = {y.mean():.2f}")
    ax.axvline(float(y.median()), linestyle=":", label=f"Median = {y.median():.2f}")
    ax.set_xlabel("IMDb Rating")
    ax.set_ylabel("Number of movies")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    if "release_year" in train_df.columns:
        year_stats = train_df.groupby("release_year").agg(
            count=("target_rating", "size"),
            mean=("target_rating", "mean"),
            median=("target_rating", "median"),
            std=("target_rating", "std"),
        )
        year_stats.to_csv(output_dir / "year_statistics.csv")
    return out_path


def _save_genre_statistics(
    train_df: pd.DataFrame,
    y: pd.Series,
    genre_cols: list[str],
    output_dir: Path,
) -> Path | None:
    if not genre_cols:
        return None
    overall_mean = float(y.mean())
    rows = []
    for col in genre_cols:
        mask = train_df[col] == 1
        ratings = y.loc[mask]
        rows.append(
            {
                "genre": col.removeprefix("genre_"),
                "count": int(mask.sum()),
                "frequency_pct": float(mask.mean() * 100.0),
                "mean_rating": float(ratings.mean()) if not ratings.empty else np.nan,
                "median_rating": float(ratings.median()) if not ratings.empty else np.nan,
                "std_rating": float(ratings.std()) if len(ratings) > 1 else np.nan,
                "rating_gap": float(ratings.mean() - overall_mean) if not ratings.empty else np.nan,
            }
        )
    genre_stats = pd.DataFrame(rows).sort_values("count", ascending=False)
    genre_stats.to_csv(output_dir / "genre_statistics.csv", index=False)

    plot_df = genre_stats.loc[genre_stats["count"] > 0].sort_values("mean_rating")
    if plot_df.empty:
        return None

    out_path = output_dir / "eda_genre_rating.png"
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(plot_df))))
    ax.barh(plot_df["genre"], plot_df["mean_rating"])
    ax.axvline(overall_mean, linestyle="--", label="Overall mean")
    ax.set_xlabel("Mean IMDb Rating")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _save_quality_and_missing(
    x_train: pd.DataFrame,
    y: pd.Series,
    output_dir: Path,
) -> tuple[list[str], Path | None]:
    quality = pd.DataFrame(
        {
            "dtype": x_train.dtypes.astype(str),
            "missing_pct": x_train.isna().mean() * 100.0,
            "unique": x_train.nunique(),
            "variance": x_train.var(),
            "min": x_train.min(),
            "max": x_train.max(),
            "mean": x_train.mean(),
            "median": x_train.median(),
            "std": x_train.std(),
        }
    ).sort_values("missing_pct", ascending=False)
    quality.to_csv(output_dir / "feature_quality.csv")

    constant_features = quality.loc[quality["unique"] <= 1].index.tolist()

    impact_rows = []
    for col in x_train.columns:
        mask = x_train[col].isna()
        if mask.any() and (~mask).any():
            miss_r = y.loc[mask]
            obs_r = y.loc[~mask]
            impact_rows.append(
                {
                    "feature": col,
                    "missing_count": int(mask.sum()),
                    "missing_pct": float(mask.mean() * 100.0),
                    "mean_rating_missing": float(miss_r.mean()),
                    "mean_rating_observed": float(obs_r.mean()),
                    "rating_difference": float(obs_r.mean() - miss_r.mean()),
                }
            )
    pd.DataFrame(impact_rows).to_csv(output_dir / "missing_value_impact.csv", index=False)

    missing_series = quality.loc[quality["missing_pct"] > 0, "missing_pct"]
    if missing_series.empty:
        return constant_features, None

    out_path = output_dir / "eda_missing_values.png"
    fig, ax = plt.subplots(figsize=(10, max(3, 0.45 * len(missing_series))))
    missing_series.sort_values().plot.barh(ax=ax)
    ax.set_xlabel("Missing values (%)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return constant_features, out_path


def _save_correlations(
    x_train: pd.DataFrame,
    y: pd.Series,
    valid_cols: list[str],
    output_dir: Path,
) -> Path | None:
    if not valid_cols:
        return None
    target_corr = pd.DataFrame(
        {
            "pearson": x_train[valid_cols].corrwith(y, method="pearson"),
            "spearman": x_train[valid_cols].corrwith(y, method="spearman"),
        }
    )
    target_corr["abs_spearman"] = target_corr["spearman"].abs()
    target_corr.sort_values("abs_spearman", ascending=False).to_csv(
        output_dir / "target_correlation.csv"
    )

    corr_matrix = x_train[valid_cols].corr(method="spearman")
    high_pairs = []
    for i, col1 in enumerate(valid_cols):
        for col2 in valid_cols[i + 1 :]:
            val = corr_matrix.loc[col1, col2]
            if pd.notna(val) and abs(float(val)) >= 0.85:
                overlap = int((x_train[col1].notna() & x_train[col2].notna()).sum())
                high_pairs.append(
                    {
                        "feature_1": col1,
                        "feature_2": col2,
                        "correlation": float(val),
                        "overlap_samples": overlap,
                    }
                )
    pd.DataFrame(
        high_pairs,
        columns=["feature_1", "feature_2", "correlation", "overlap_samples"],
    ).to_csv(output_dir / "high_correlation_pairs.csv", index=False)

    out_path = output_dir / "eda_correlation_heatmap.png"
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_matrix.fillna(0.0), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(valid_cols)))
    ax.set_yticks(range(len(valid_cols)))
    ax.set_xticklabels(valid_cols, rotation=90, fontsize=7)
    ax.set_yticklabels(valid_cols, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _save_mutual_information(
    x_train: pd.DataFrame,
    y: pd.Series,
    valid_cols: list[str],
    output_dir: Path,
    *,
    random_state: int,
) -> Path | None:
    if not valid_cols or len(x_train) < 10:
        return None
    x_mi = x_train[valid_cols].copy()
    medians = x_mi.median()
    x_mi = x_mi.fillna(medians).fillna(0.0)

    discrete_mask = np.array(
        [
            col.startswith("genre_")
            or col.startswith("is_debut_")
            or col.endswith("_count")
            or col.endswith("_sum")
            for col in valid_cols
        ],
        dtype=bool,
    )
    n_neighbors = min(5, max(1, len(x_mi) - 1))
    mi = mutual_info_regression(
        x_mi,
        y,
        discrete_features=discrete_mask,
        random_state=random_state,
        n_neighbors=n_neighbors,
    )
    mi_df = pd.DataFrame({"feature": valid_cols, "mutual_information": mi}).sort_values(
        "mutual_information",
        ascending=False,
    )
    mi_df.to_csv(output_dir / "mutual_information.csv", index=False)

    out_path = output_dir / "eda_mutual_information.png"
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(mi_df))))
    mi_df.sort_values("mutual_information").plot.barh(
        x="feature",
        y="mutual_information",
        ax=ax,
        legend=False,
    )
    ax.set_xlabel("Mutual Information")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _save_text_coverage(train_df: pd.DataFrame, output_dir: Path) -> Path | None:
    if "movie_text" not in train_df.columns:
        return None
    movie_texts = train_df["movie_text"].astype(str)
    text_stats = pd.DataFrame(
        {
            "title_chars": (
                train_df["primary_title"].astype(str).str.len()
                if "primary_title" in train_df.columns
                else 0
            ),
            "text_chars": movie_texts.str.len(),
            "text_words": movie_texts.str.split().str.len(),
        }
    )
    text_stats.describe().to_csv(output_dir / "text_statistics.csv")

    coverage_rows = []
    for field in _TEXT_FIELDS:
        values = movie_texts.str.extract(
            rf"(?:^|\|\s*){field}:\s*([^|]*)", expand=False
        ).str.strip()
        missing_mask = values.isna() | values.fillna("").str.lower().isin(
            ["", "unknown", "none", "n/a", "missing"]
        )
        coverage_rows.append(
            {
                "field": field,
                "missing_count": int(missing_mask.sum()),
                "missing_pct": float(missing_mask.mean() * 100.0),
            }
        )
    pd.DataFrame(coverage_rows).to_csv(output_dir / "text_coverage.csv", index=False)

    out_path = output_dir / "eda_text_length.png"
    fig, ax = plt.subplots(figsize=(9, 4))
    text_stats["text_words"].hist(bins=30, ax=ax)
    ax.set_xlabel("Number of words")
    ax.set_ylabel("Number of movies")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_eda_reports(
    df: pd.DataFrame,
    output_dir: Path,
    *,
    train_only: bool = True,
    compute_mi: bool = True,
    random_state: int = 42,
) -> list[Path]:
    """Xuat cac bieu do `eda_*.png` & bang CSV tong hop chi tren tap train (khop Cells 9-18)."""
    if "target_rating" not in df.columns:
        raise ValueError("Input DataFrame is missing required 'target_rating' column.")

    train_df = _select_train_slice(df, train_only=train_only)
    train_df = train_df.loc[train_df["target_rating"].notna()].copy()
    if train_df.empty:
        raise ValueError("No valid training rows available for EDA.")

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = [col for col in FEATURE_COLUMNS if col in train_df.columns]
    if not feature_cols:
        raise ValueError("Input DataFrame contains none of the expected FEATURE_COLUMNS.")

    x_train = train_df[feature_cols].copy()
    y_train = pd.to_numeric(train_df["target_rating"], errors="coerce")
    genre_cols = [col for col in feature_cols if col.startswith("genre_")]

    generated: list[Path] = [_save_target_distribution(train_df, y_train, output_dir)]

    genre_png = _save_genre_statistics(train_df, y_train, genre_cols, output_dir)
    if genre_png is not None:
        generated.append(genre_png)

    constant_features, missing_png = _save_quality_and_missing(x_train, y_train, output_dir)
    if missing_png is not None:
        generated.append(missing_png)

    valid_cols = [col for col in feature_cols if col not in constant_features]
    corr_png = _save_correlations(x_train, y_train, valid_cols, output_dir)
    if corr_png is not None:
        generated.append(corr_png)

    if compute_mi:
        mi_png = _save_mutual_information(
            x_train,
            y_train,
            valid_cols,
            output_dir,
            random_state=random_state,
        )
        if mi_png is not None:
            generated.append(mi_png)

    text_png = _save_text_coverage(train_df, output_dir)
    if text_png is not None:
        generated.append(text_png)

    return generated
