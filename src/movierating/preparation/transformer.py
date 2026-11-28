"""FeatureTransformer dung chung cho Train (TV3) va Inference API (TV5) (Owner: TV2)."""

from typing import Any

import pandas as pd


class FeatureTransformer:
    """Dam bao khong co Train-Inference Skew giua batch training va on-demand prediction."""

    def fit_transform_batch(self, db_conn: Any) -> pd.DataFrame:
        """Tao full feature_table.parquet va luu cac artifact phu tro (PCA, lookup)."""
        raise NotImplementedError("TODO(TV2): Cai dat fit_transform_batch")

    def transform_single_movie(self, raw_movie: dict[str, Any], db_conn: Any) -> pd.DataFrame:
        """Bien doi 1 phim moi tu fetch_movie_ondemand thanh dung 1 dong vector X chuan."""
        raise NotImplementedError("TODO(TV2): Cai dat transform_single_movie")
