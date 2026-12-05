"""Pydantic v2 schemas thuc thi Raw Data Contract & Prediction API Contract."""

from datetime import date
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class WikiMovieRecord(BaseModel):
    """Ban ghi du lieu Wikidata/Wikipedia da validate theo Raw Data Contract (TV1)."""

    tconst: str = Field(..., description="Ma dinh danh IMDb (bat dau bang 'tt').")
    wikidata_id: str | None = None
    enwiki_title: str | None = None
    as_of_date: date
    rev_id: int | None = None
    budget_raw: str | None = None
    budget_amount: float | None = Field(default=None, ge=0.0)
    budget_currency: str | None = None
    countries: list[str] = Field(default_factory=list)
    production_companies: list[str] = Field(default_factory=list)
    plot_summary: str | None = None
    infobox_json: str | None = None
    data_source: str = Field(
        default="wikidata_wikipedia",
        description="Nguon du lieu (wikidata_wikipedia | tmdb_fallback | ket hop).",
    )
    supports_as_of: bool = Field(
        default=True,
        description="True neu ban ghi duoc thu thap dung moc as_of_date (chong leakage).",
    )
    field_provenance: dict[str, str] = Field(
        default_factory=dict,
        description="Anh xa ten truong -> ten nguon cung cap gia tri do (ADR-0001).",
    )

    @field_validator("tconst")
    @classmethod
    def validate_tconst(cls, value: str) -> str:
        if not value.startswith("tt") or len(value) < 4:
            raise ValueError("tconst phai bat dau bang 'tt' (vi du: tt0499549)")
        return value


class SourceEnrichmentRecord(BaseModel):
    """Ban ghi Bronze doc lap theo tung nguon (khong ep bat buoc tconst) theo ADR-0001."""

    source_name: str = Field(
        ..., min_length=1, description="Ten nguon du lieu (vd wikidata, tmdb)."
    )
    source_record_id: str = Field(..., min_length=1, description="Khoa ban ghi tai nguon goc.")
    tconst_hint: str | None = Field(
        default=None,
        description="Ma IMDb tt... neu nguon co san; cho phep None de TV2 match fuzzy.",
    )
    title: str | None = None
    release_year: int | None = Field(default=None, ge=1800, le=2100)
    as_of_date: date
    supports_as_of: bool = False
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tconst_hint")
    @classmethod
    def validate_tconst_hint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not stripped.startswith("tt") or len(stripped) < 4:
            raise ValueError("tconst_hint phai bat dau bang 'tt' hoac None")
        return stripped


class ConfidenceInterval(BaseModel):
    """Khoang tin cay Conformal Prediction (TV4)."""

    lower: float = Field(..., ge=1.0, le=10.0)
    upper: float = Field(..., ge=1.0, le=10.0)
    coverage: float = Field(default=0.80, gt=0.0, lt=1.0)


class ShapFactor(BaseModel):
    """Mot yeu to anh huong toi diem du doan tu SHAP (TV4)."""

    feature: str
    value: Any
    shap_impact: float


class PredictRequest(BaseModel):
    """Input JSON cho endpoint POST /predict (TV5)."""

    imdb_id: str | None = Field(default=None, description="Ma IMDb, vi du 'tt15398776'")
    title: str | None = Field(default=None, description="Ten phim neu chua biet IMDb ID")
    release_year: int | None = Field(default=None, ge=1900, le=2035)
    as_of_date: date | None = Field(
        default=None,
        description="Moc thoi gian as-of tuy chon (vd T-7 cho Prospective Eval Wave 3).",
    )

    @model_validator(mode="after")
    def require_imdb_id_or_title(self) -> "PredictRequest":
        has_id = bool(self.imdb_id and self.imdb_id.strip())
        has_title = bool(self.title and self.title.strip())
        if not (has_id or has_title):
            raise ValueError("Phai cung cap it nhat 'imdb_id' hoac 'title'.")
        return self


class PredictResponse(BaseModel):
    """Output JSON chuan cho endpoint POST /predict (TV5)."""

    imdb_id: str | None
    title: str
    as_of_date: date
    predicted_rating: float = Field(..., ge=1.0, le=10.0)
    confidence_interval: ConfidenceInterval
    top_factors: list[ShapFactor]
    model_version: str
    data_source: str
    warnings: list[str] = Field(default_factory=list)
