"""Chuan hoa ten phim, quy doi ngan sach ve USD va lam sach metadata (Owner: TV2)."""

import json
import math
import re
import unicodedata

MIN_RUNTIME_MINUTES = 30
MAX_RUNTIME_MINUTES = 360

FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "$": 1.0,
    "US$": 1.0,
    "EUR": 1.08,
    "€": 1.08,
    "GBP": 1.27,
    "£": 1.27,
    "CAD": 0.74,
    "CA$": 0.74,
    "AUD": 0.66,
    "A$": 0.66,
    "JPY": 0.0067,
    "¥": 0.0067,
    "INR": 0.012,
    "₹": 0.012,
    "CNY": 0.14,
    "RMB": 0.14,
    "KRW": 0.00073,
    "₩": 0.00073,
    "CHF": 1.13,
    "HKD": 0.128,
    "MXN": 0.058,
    "BRL": 0.19,
    "SEK": 0.095,
    "NOK": 0.094,
    "RUB": 0.011,
    "united states dollar": 1.0,
    "us dollar": 1.0,
    "euro": 1.08,
    "pound sterling": 1.27,
    "british pound": 1.27,
    "canadian dollar": 0.74,
    "australian dollar": 0.66,
    "japanese yen": 0.0067,
    "indian rupee": 0.012,
    "renminbi": 0.14,
    "chinese yuan": 0.14,
    "south korean won": 0.00073,
    "swiss franc": 1.13,
    "hong kong dollar": 0.128,
}

_FX_TO_USD_LOWER: dict[str, float] = {key.lower(): rate for key, rate in FX_TO_USD.items()}

BUDGET_MULTIPLIERS: dict[str, float] = {
    "billion": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
    "b": 1_000_000_000.0,
    "million": 1_000_000.0,
    "mn": 1_000_000.0,
    "m": 1_000_000.0,
    "thousand": 1_000.0,
    "k": 1_000.0,
}

IMDB_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Film-Noir",
    "Game-Show",
    "History",
    "Horror",
    "Music",
    "Musical",
    "Mystery",
    "News",
    "Romance",
    "Sci-Fi",
    "Short",
    "Sport",
    "Talk-Show",
    "Thriller",
    "War",
    "Western",
)

_GENRE_KEY_MAP: dict[str, str] = {
    genre.lower(): f"genre_{genre.replace('-', '_')}" for genre in IMDB_GENRES
}

_PAREN_YEAR_RE = re.compile(r"\(\s*\d{4}[^)]*\)")
_TRAILING_ARTICLE_RE = re.compile(r"^(.+?),\s*(?:the|a|an)\s*$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+(?=\S)")

_CITATION_RE = re.compile(r"\[[^\]]*\]")
_NEGATIVE_CURRENCY_RE = re.compile(r"(?:^|\s)-\s*(?:US\$|CA\$|A\$|[$€£¥₹₩])")
_CURRENCY_RE = re.compile(
    r"(?:US\$|CA\$|A\$|\b(?:USD|EUR|GBP|CAD|AUD|JPY|INR|CNY|RMB|KRW|CHF|HKD|MXN|BRL|SEK|NOK|RUB)\b|[$€£¥₹₩])",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    r"(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?))"
    r"\s*(?:-|to)\s*"
    r"(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?))",
    re.IGNORECASE,
)
_SINGLE_NUM_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_MULTIPLIER_RE = re.compile(
    r"\b(billion|bn|million|mn|thousand)\b|(?<=\d)\s*([bmk])\b",
    re.IGNORECASE,
)


def normalize_title(title: str | None) -> str:
    """Chuan hoa ten phim (chu thuong, bo dau cau, bo mao tu dau cau) de matching."""
    if not title:
        return ""

    decomposed = unicodedata.normalize("NFKD", title)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = ascii_folded.lower()
    cleaned = _PAREN_YEAR_RE.sub(" ", cleaned).strip()

    trailing_match = _TRAILING_ARTICLE_RE.match(cleaned)
    if trailing_match:
        cleaned = trailing_match.group(1)

    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    return cleaned


def parse_budget_to_usd(budget_raw: str | None) -> float | None:
    """Quy doi chuoi ngan sach ('$50 million', 'EUR 10M', ...) ve USD hoac None."""
    if not isinstance(budget_raw, str) or not budget_raw.strip():
        return None

    cleaned = _CITATION_RE.sub(" ", budget_raw)
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-").strip()
    if _NEGATIVE_CURRENCY_RE.search(cleaned):
        return None

    currency_match = _CURRENCY_RE.search(cleaned)
    currency_key = currency_match.group(0).lower() if currency_match else "usd"
    fx_rate = _FX_TO_USD_LOWER.get(currency_key)
    if fx_rate is None:
        return None

    range_match = _RANGE_RE.search(cleaned)
    if range_match:
        low = float(range_match.group(1).replace(",", ""))
        high = float(range_match.group(2).replace(",", ""))
        if not (math.isfinite(low) and math.isfinite(high)) or low <= 0 or high <= 0:
            return None
        base_value = (low + high) / 2.0
    else:
        num_match = _SINGLE_NUM_RE.search(cleaned)
        if not num_match:
            return None
        base_value = float(num_match.group(0).replace(",", ""))
        if not math.isfinite(base_value) or base_value <= 0:
            return None

    mult_match = _MULTIPLIER_RE.search(cleaned)
    multiplier = 1.0
    if mult_match:
        unit_token = (mult_match.group(1) or mult_match.group(2)).lower()
        multiplier = BUDGET_MULTIPLIERS.get(unit_token, 1.0)

    usd_value = base_value * multiplier * fx_rate
    if not math.isfinite(usd_value) or usd_value <= 0:
        return None
    return round(usd_value, 2)


def resolve_budget_to_usd(
    budget_amount: float | int | None,
    budget_currency: str | None,
    budget_raw: str | None = None,
) -> float | None:
    """Uu tien quy doi (budget_amount, budget_currency) tu Wikidata, fallback sang budget_raw."""
    if (
        budget_amount is not None
        and not isinstance(budget_amount, bool)
        and isinstance(budget_amount, int | float)
    ):
        amount = float(budget_amount)
        if math.isfinite(amount) and amount > 0:
            if budget_currency is None or not budget_currency.strip():
                return round(amount, 2)
            fx_rate = _FX_TO_USD_LOWER.get(budget_currency.strip().lower())
            if fx_rate is not None:
                return round(amount * fx_rate, 2)

    return parse_budget_to_usd(budget_raw)


def extract_budget_features(
    budget_amount: float | int | None = None,
    budget_currency: str | None = None,
    budget_raw: str | None = None,
) -> dict[str, float | int | None]:
    """Trich xuat bo 3 dac trung ngan sach: budget_usd, log_budget_usd, is_budget_missing."""
    budget_usd = resolve_budget_to_usd(budget_amount, budget_currency, budget_raw)
    if budget_usd is None:
        return {
            "budget_usd": None,
            "log_budget_usd": None,
            "is_budget_missing": 1,
        }
    return {
        "budget_usd": budget_usd,
        "log_budget_usd": math.log1p(budget_usd),
        "is_budget_missing": 0,
    }


def clean_runtime(runtime_minutes: int | float | None) -> int | None:
    """Giu runtime trong khoang hop le [30, 360] phut; ngoai khoang tra ve None."""
    if (
        runtime_minutes is None
        or isinstance(runtime_minutes, bool)
        or not isinstance(runtime_minutes, int | float)
    ):
        return None

    value = float(runtime_minutes)
    if not math.isfinite(value):
        return None

    rounded = round(value)
    if rounded < MIN_RUNTIME_MINUTES or rounded > MAX_RUNTIME_MINUTES:
        return None
    return rounded


def _extract_raw_tokens(raw: str | list[str] | tuple[str, ...] | None) -> list[object]:
    """Extract raw candidate elements from list/tuple, JSON array string, or CSV string."""
    if raw is None:
        return []
    if isinstance(raw, list | tuple):
        return list(raw)
    if not isinstance(raw, str):
        return []
    text = raw.strip()
    if not text or text == r"\N":
        return []
    if not text.startswith("["):
        return text.split(",")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def parse_string_list(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Chuan hoa chuoi JSON list, chuoi phan tach dau phay, hoac list/tuple thanh list[str]."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in _extract_raw_tokens(raw):
        if item is None:
            continue
        val = str(item).strip()
        if not val or val == r"\N" or val in seen:
            continue
        seen.add(val)
        cleaned.append(val)
    return cleaned


def encode_genres(genres_raw: str | list[str] | None) -> dict[str, int]:
    """Ma hoa multi-hot cho 26 the loai chuan IMDb theo thu tu co dinh."""
    encoded: dict[str, int] = {key: 0 for key in _GENRE_KEY_MAP.values()}
    for token in parse_string_list(genres_raw):
        key = _GENRE_KEY_MAP.get(token.lower())
        if key is not None:
            encoded[key] = 1
    return encoded
