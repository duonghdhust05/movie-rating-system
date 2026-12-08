"""FeatureBlock chuan as-of t0 cho nguon Wikidata Extended (P577, P179, P364, P750, P2130) - TV2.

Mac dinh (`include_distributor_features=False`) chi xuat 19 cot sach khong gom nhom P750
(`WD_EXTENDED_CLEAN_OUTPUT_COLUMNS`) de tranh proxy leakage (`wd_num_distributors` co
`r_votes = 0.661` do streaming/VOD cong don sau cong chieu). Bat `True` cho Ablation.
"""

import json
import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from movierating.ingestion.wikidata_extended import WIKIDATA_EXTENDED_SOURCE_NAME
from movierating.preparation.cleaners import resolve_budget_to_usd

TOP_LANGUAGES: tuple[str, ...] = (
    "english",
    "hindi",
    "japanese",
    "korean",
    "french",
    "spanish",
    "mandarin",
    "german",
    "italian",
)
_LANG_COL_MAP: dict[str, str] = {
    "english": "wd_lang_en",
    "hindi": "wd_lang_hi",
    "japanese": "wd_lang_ja",
    "korean": "wd_lang_ko",
    "french": "wd_lang_fr",
    "spanish": "wd_lang_es",
    "mandarin": "wd_lang_zh",
    "standard chinese": "wd_lang_zh",
    "chinese": "wd_lang_zh",
    "cantonese": "wd_lang_zh",
    "german": "wd_lang_de",
    "italian": "wd_lang_it",
}
_LANG_COLUMNS: tuple[str, ...] = (
    "wd_lang_en",
    "wd_lang_hi",
    "wd_lang_ja",
    "wd_lang_ko",
    "wd_lang_fr",
    "wd_lang_es",
    "wd_lang_zh",
    "wd_lang_de",
    "wd_lang_it",
    "wd_lang_other",
)

_MAJOR_DISTRIBUTOR_TOKENS: tuple[str, ...] = (
    "universal pictures",
    "warner bros",
    "walt disney",
    "sony pictures",
    "columbia pictures",
    "paramount pictures",
    "20th century",
    "twentieth century",
    "metro-goldwyn-mayer",
    "lionsgate",
    "united artists",
)
_PRESTIGE_DISTRIBUTOR_TOKENS: tuple[str, ...] = (
    "a24",
    "searchlight",
    "focus features",
    "neon",
    "sony pictures classics",
    "mubi",
    "criterion",
    "studiocanal",
    "pathé",
    "pathe",
    "ifc films",
    "magnolia pictures",
)
_STREAMING_DISTRIBUTOR_TOKENS: tuple[str, ...] = (
    "netflix",
    "amazon",
    "prime video",
    "apple tv",
    "hulu",
    "hbo max",
    "max",
    "disney+",
    "peacock",
    "paramount+",
    "tubi",
    "shudder",
)

WD_DISTRIBUTOR_PROXY_COLUMNS: tuple[str, ...] = (
    "wd_num_distributors",
    "wd_dist_major",
    "wd_dist_prestige",
    "wd_dist_streaming",
)
WD_EXTENDED_CLEAN_OUTPUT_COLUMNS: tuple[str, ...] = (
    "wd_release_month",
    "wd_release_month_sin",
    "wd_release_month_cos",
    "wd_is_franchise",
    *_LANG_COLUMNS,
    "wd_ext_budget_usd",
    "wd_ext_log_budget_usd",
    "wd_ext_has_budget",
    "wd_ext_num_companies",
    "is_wd_ext_missing",
)
WD_EXTENDED_OUTPUT_COLUMNS: tuple[str, ...] = (
    "wd_release_month",
    "wd_release_month_sin",
    "wd_release_month_cos",
    "wd_is_franchise",
    *WD_DISTRIBUTOR_PROXY_COLUMNS,
    *_LANG_COLUMNS,
    "wd_ext_budget_usd",
    "wd_ext_log_budget_usd",
    "wd_ext_has_budget",
    "wd_ext_num_companies",
    "is_wd_ext_missing",
)


def _classify_distributors(distributors: list[str]) -> tuple[float, float, float]:
    lowered = [d.lower() for d in distributors if isinstance(d, str)]
    is_major = float(any(tok in d for d in lowered for tok in _MAJOR_DISTRIBUTOR_TOKENS))
    is_prestige = float(any(tok in d for d in lowered for tok in _PRESTIGE_DISTRIBUTOR_TOKENS))
    is_streaming = float(any(tok in d for d in lowered for tok in _STREAMING_DISTRIBUTOR_TOKENS))
    return is_major, is_prestige, is_streaming


def _encode_languages(languages: list[str]) -> dict[str, float]:
    encoded = {col: 0.0 for col in _LANG_COLUMNS}
    for lang in languages:
        if not isinstance(lang, str) or not lang.strip():
            continue
        col = _LANG_COL_MAP.get(lang.strip().lower(), "wd_lang_other")
        encoded[col] = 1.0
    return encoded


def _parse_pub_month(raw_date: Any) -> tuple[float, float, float]:
    if not isinstance(raw_date, str) or len(raw_date.strip()) < 10:
        return np.nan, np.nan, np.nan
    try:
        parsed = date.fromisoformat(raw_date.strip()[:10])
    except ValueError:
        return np.nan, np.nan, np.nan
    month = float(parsed.month)
    angle = 2.0 * math.pi * (month - 1.0) / 12.0
    return month, float(math.sin(angle)), float(math.cos(angle))


def load_wikidata_extended_lookup_from_db(db_conn: Any) -> pd.DataFrame:
    """Doc ban ghi sach `supports_as_of = TRUE` cua `wikidata_extended` tu Bronze."""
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
            WHERE source_name = ?
              AND supports_as_of = TRUE
              AND tconst_hint IS NOT NULL
        ) AS ranked
        WHERE rn = 1
        """,
        [WIKIDATA_EXTENDED_SOURCE_NAME],
    ).fetchall()

    if not rows:
        return pd.DataFrame(columns=["tconst", *WD_EXTENDED_OUTPUT_COLUMNS])

    records: list[dict[str, Any]] = []
    for tconst, payload_raw in rows:
        try:
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else {}
        except json.JSONDecodeError:
            payload = {}
        if not payload or not payload.get("wikidata_id"):
            continue

        month, month_sin, month_cos = _parse_pub_month(payload.get("earliest_pub_date"))
        distributors = payload.get("distributors") or []
        series_names = payload.get("series_names") or []
        languages = payload.get("original_languages") or []
        companies = payload.get("production_companies") or []

        is_major, is_prestige, is_streaming = _classify_distributors(distributors)
        lang_feats = _encode_languages(languages)

        budget_usd = resolve_budget_to_usd(
            payload.get("budget_amount"),
            payload.get("budget_currency"),
            None,
        )
        log_budget = float(math.log1p(budget_usd)) if budget_usd is not None else np.nan

        records.append(
            {
                "tconst": str(tconst).strip(),
                "wd_release_month": month,
                "wd_release_month_sin": month_sin,
                "wd_release_month_cos": month_cos,
                "wd_is_franchise": float(len(series_names) > 0),
                "wd_num_distributors": float(len(distributors)),
                "wd_dist_major": is_major,
                "wd_dist_prestige": is_prestige,
                "wd_dist_streaming": is_streaming,
                **lang_feats,
                "wd_ext_budget_usd": float(budget_usd) if budget_usd is not None else np.nan,
                "wd_ext_log_budget_usd": log_budget,
                "wd_ext_has_budget": 1.0 if budget_usd is not None else 0.0,
                "wd_ext_num_companies": float(len(companies)),
                "is_wd_ext_missing": 0.0,
            }
        )
    if not records:
        return pd.DataFrame(columns=["tconst", *WD_EXTENDED_OUTPUT_COLUMNS])
    return pd.DataFrame(records)


class WikidataExtendedFeatureBlock:
    """FeatureBlock 100% sach as-of t0 (ADR-0001): P577, P179, P364, P750 + budget backfill.

    Mac dinh `include_distributor_features=False` (fail-closed chong P750 post-release VOD proxy).
    """

    name = WIKIDATA_EXTENDED_SOURCE_NAME

    def __init__(
        self,
        lookup_df: pd.DataFrame,
        *,
        include_distributor_features: bool = False,
    ) -> None:
        self.include_distributor_features = include_distributor_features
        self.output_columns: tuple[str, ...] = (
            WD_EXTENDED_OUTPUT_COLUMNS
            if include_distributor_features
            else WD_EXTENDED_CLEAN_OUTPUT_COLUMNS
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
        missing_idx = self.output_columns.index("is_wd_ext_missing")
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
        include_distributor_features: bool = False,
    ) -> "WikidataExtendedFeatureBlock":
        """Khoi tao FeatureBlock truc tiep tu Bronze `source_enrichment_raw`."""
        return cls(
            load_wikidata_extended_lookup_from_db(db_conn),
            include_distributor_features=include_distributor_features,
        )

    def fit(
        self,
        df: pd.DataFrame,
        *,
        train_mask: pd.Series | None = None,
    ) -> "WikidataExtendedFeatureBlock":
        _ = (df, train_mask)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        if n == 0 or "tconst" not in df.columns or self._lookup_df.empty:
            out = pd.DataFrame(
                {col: np.full(n, np.nan, dtype=np.float64) for col in self.output_columns},
                index=df.index,
            )
            out["is_wd_ext_missing"] = np.ones(n, dtype=np.float64)
            return out

        if n <= 32:
            return self._transform_small(df)

        key_df = pd.DataFrame({"tconst": df["tconst"].astype("string").str.strip()})
        lookup_cols = ["tconst", *[c for c in self.output_columns if c in self._lookup_df.columns]]
        merged = key_df.merge(self._lookup_df[lookup_cols], on="tconst", how="left")
        merged.index = df.index
        merged["is_wd_ext_missing"] = merged["is_wd_ext_missing"].fillna(1.0).astype("float64")
        for col in self.output_columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").astype("float64")
        return merged[list(self.output_columns)]
