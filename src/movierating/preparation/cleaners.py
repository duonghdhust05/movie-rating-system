"""Chuan hoa ten phim, quy doi ngan sach ve USD va lam sach runtime (Owner: TV2)."""


def normalize_title(title: str) -> str:
    """Chuan hoa ten phim (chu thuong, bo dau cau, bo mao tu dau cau) de matching."""
    raise NotImplementedError("TODO(TV2): Cai dat normalize_title")


def parse_budget_to_usd(budget_raw: str | None) -> float | None:
    """Quy doi chuoi ngan sach ('$50 million', 'EUR 10M', ...) ve USD hoac None."""
    raise NotImplementedError("TODO(TV2): Cai dat parse_budget_to_usd")


def clean_runtime(runtime_minutes: int | float | None) -> int | None:
    """Giu runtime trong khoang hop le [30, 360] phut; ngoai khoang tra ve None."""
    raise NotImplementedError("TODO(TV2): Cai dat clean_runtime")
