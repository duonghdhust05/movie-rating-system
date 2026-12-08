"""FeatureBlock plugin cho nguon IMDb title.akas trong Bronze `source_enrichment_raw` (TV2).

Mac dinh (`include_count_features=False`) chi xuat nhom dac trung thi truong/lien hoan phim
(`AKAS_CLEAN_OUTPUT_COLUMNS`) de tranh proxy leakage voi `num_votes` (`r ~ 0.76` o cac cot dem).
Bat `include_count_features=True` chi dung cho Ablation Study co kiem soat cua TV3/TV4.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from movierating.ingestion.imdb_akas import IMDB_AKAS_SOURCE_NAME

AKAS_CLEAN_OUTPUT_COLUMNS: tuple[str, ...] = (
    "akas_has_us",
    "akas_has_gb",
    "akas_has_jp",
    "akas_has_in",
    "akas_has_fr",
    "akas_has_festival",
    "is_akas_missing",
)
AKAS_COUNT_PROXY_COLUMNS: tuple[str, ...] = (
    "akas_num_titles",
    "akas_log_num_titles",
    "akas_num_regions",
    "akas_num_languages",
)
AKAS_OUTPUT_COLUMNS: tuple[str, ...] = AKAS_COUNT_PROXY_COLUMNS + AKAS_CLEAN_OUTPUT_COLUMNS


def load_akas_lookup_from_db(db_conn: Any) -> pd.DataFrame:
    """Doc ban ghi moi nhat cua nguon `imdb_akas` tu bang Bronze `source_enrichment_raw`."""
    rows = db_conn.execute(
        """
        SELECT tconst_hint, payload_json
        FROM (
            SELECT
                tconst_hint,
                payload_json,
                ROW_NUMBER() OVER (
                    PARTITION BY tconst_hint
                    ORDER BY as_of_date DESC, fetched_at DESC
                ) AS rn
            FROM source_enrichment_raw
            WHERE source_name = ? AND tconst_hint IS NOT NULL
        ) AS ranked
        WHERE rn = 1
        """,
        [IMDB_AKAS_SOURCE_NAME],
    ).fetchall()

    if not rows:
        return pd.DataFrame(columns=["tconst", *AKAS_OUTPUT_COLUMNS])

    records: list[dict[str, Any]] = []
    for tconst, payload_raw in rows:
        try:
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else {}
        except json.JSONDecodeError:
            payload = {}
        num_titles = float(payload.get("akas_num_titles") or 0.0)
        records.append(
            {
                "tconst": str(tconst).strip(),
                "akas_num_titles": num_titles,
                "akas_log_num_titles": float(np.log1p(max(num_titles, 0.0))),
                "akas_num_regions": float(payload.get("akas_num_regions") or 0.0),
                "akas_num_languages": float(payload.get("akas_num_languages") or 0.0),
                "akas_has_us": float(payload.get("akas_has_us") or 0.0),
                "akas_has_gb": float(payload.get("akas_has_gb") or 0.0),
                "akas_has_jp": float(payload.get("akas_has_jp") or 0.0),
                "akas_has_in": float(payload.get("akas_has_in") or 0.0),
                "akas_has_fr": float(payload.get("akas_has_fr") or 0.0),
                "akas_has_festival": float(payload.get("akas_has_festival") or 0.0),
                "is_akas_missing": 0.0,
            }
        )
    return pd.DataFrame(records)


class ImdbAkasFeatureBlock:
    """FeatureBlock chuan OCP (ADR-0001): cam vao FeatureTransformer(extra_blocks=[...]).

    Mac dinh `include_count_features=False` (fail-closed chong popularity proxy leakage).
    """

    name = IMDB_AKAS_SOURCE_NAME

    def __init__(
        self,
        lookup_df: pd.DataFrame,
        *,
        include_count_features: bool = False,
    ) -> None:
        self.include_count_features = include_count_features
        self.output_columns: tuple[str, ...] = (
            AKAS_OUTPUT_COLUMNS if include_count_features else AKAS_CLEAN_OUTPUT_COLUMNS
        )
        self._lookup_df = lookup_df.drop_duplicates(subset=["tconst"], keep="first").copy()
        self._lookup_map: dict[str, tuple[float, ...]] | None = None

    def _ensure_lookup_map(self) -> dict[str, tuple[float, ...]]:
        if self._lookup_map is not None:
            return self._lookup_map
        if self._lookup_df.empty:
            self._lookup_map = {}
            return self._lookup_map
        keys = self._lookup_df["tconst"].astype("string").str.strip().tolist()
        col_arrays = [
            pd.to_numeric(self._lookup_df[col], errors="coerce").to_numpy(dtype=np.float64)
            if col in self._lookup_df.columns
            else np.full(len(self._lookup_df), np.nan, dtype=np.float64)
            for col in self.output_columns
        ]
        self._lookup_map = {
            str(k): tuple(float(arr[i]) for arr in col_arrays)
            for i, k in enumerate(keys)
            if k is not None and not pd.isna(k)
        }
        return self._lookup_map

    def _transform_small(self, df: pd.DataFrame) -> pd.DataFrame:
        lookup_map = self._ensure_lookup_map()
        missing_idx = self.output_columns.index("is_akas_missing")
        default_row = [np.nan] * len(self.output_columns)
        default_row[missing_idx] = 1.0
        default_tuple = tuple(default_row)

        raw_keys = df["tconst"].tolist()
        rows = [
            lookup_map.get(str(k).strip(), default_tuple)
            if k is not None and not pd.isna(k)
            else default_tuple
            for k in raw_keys
        ]
        return pd.DataFrame(
            rows, columns=list(self.output_columns), index=df.index, dtype="float64"
        )

    @classmethod
    def from_db(
        cls,
        db_conn: Any,
        *,
        include_count_features: bool = False,
    ) -> "ImdbAkasFeatureBlock":
        """Khoi tao FeatureBlock truc tiep tu bang Bronze `source_enrichment_raw`."""
        return cls(
            load_akas_lookup_from_db(db_conn),
            include_count_features=include_count_features,
        )

    def fit(
        self,
        df: pd.DataFrame,
        *,
        train_mask: pd.Series | None = None,
    ) -> "ImdbAkasFeatureBlock":
        _ = (df, train_mask)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        if n == 0 or "tconst" not in df.columns or self._lookup_df.empty:
            out = pd.DataFrame(
                {col: np.full(n, np.nan, dtype=np.float64) for col in self.output_columns},
                index=df.index,
            )
            out["is_akas_missing"] = np.ones(n, dtype=np.float64)
            return out

        if n <= 32:
            return self._transform_small(df)

        key_df = pd.DataFrame({"tconst": df["tconst"].astype("string").str.strip()})
        lookup_cols = ["tconst", *[c for c in self.output_columns if c in self._lookup_df.columns]]
        merged = key_df.merge(self._lookup_df[lookup_cols], on="tconst", how="left")
        merged.index = df.index
        merged["is_akas_missing"] = merged["is_akas_missing"].fillna(1.0).astype("float64")
        for col in self.output_columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").astype("float64")
        return merged[list(self.output_columns)]
