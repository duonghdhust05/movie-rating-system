"""Entity Resolution 2 tang (Exact ID P345 -> Fuzzy title + year) (Owner: TV2)."""

from typing import Any

import pandas as pd


def match_imdb_and_wiki(
    movies_df: pd.DataFrame,
    wiki_df: pd.DataFrame,
    fuzzy_threshold: int = 92,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ghep IMDb va Wikipedia theo tang 1 (tconst) va tang 2 (fuzzy), tra ve DF + funnel stats."""
    raise NotImplementedError("TODO(TV2): Cai dat match_imdb_and_wiki")
