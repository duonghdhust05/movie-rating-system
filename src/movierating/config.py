"""Cau hinh trung tam & Draft Contracts v0.1 cho toan bo he thong."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "num_votes",
        "numVotes",
        "average_rating",
        "averageRating",
        "target_rating",
        "worldwide_gross",
        "domestic_gross",
        "awards",
        "num_user_reviews",
        "num_critic_reviews",
    }
)


class Settings(BaseSettings):
    """Cau hinh ung dung doc tu bien moi truong / file .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "duckdb:///data/processed/movierating.duckdb"
    RAW_DIR: Path = Path("data/raw")
    SAMPLE_DIR: Path = Path("data/sample")
    PROCESSED_DIR: Path = Path("data/processed")
    MODELS_DIR: Path = Path("models")
    REPORTS_DIR: Path = Path("docs/reports")

    # Quyet dinh Wave 0: t0 = 0 (ngay cong chieu); van cho phep truyen as_of_date T-7 o Wave 3
    PREDICTION_OFFSET_DAYS: int = 0
    MIN_NUM_VOTES: int = 100
    MIN_RELEASE_YEAR: int = 2015

    # Che do Mock cho TV5 phat trien song song tu Wave 1
    USE_MOCK: bool = True

    # Cau hinh crawler Wikimedia / Wikidata (TV1)
    WIKIDATA_USER_AGENT: str = "HUST-MovieRatingProject/0.1 (aimsitss20252@gmail.com)"
    REQUEST_TIMEOUT: int = 30
    BATCH_SIZE: int = 50
    CRAWL_SLEEP_SECONDS: float = 1.5

    # Quyet dinh Wave 0: chua dung TMDB o Wave 1; chi bat fallback o Wave 2/3 khi can
    ENABLE_TMDB_FALLBACK: bool = False
    TMDB_API_KEY: str = ""

    # Cau hinh pipeline IMDb-only Selenium moi (TV1)
    IMDB_ONLY_DATABASE_URL: str = "duckdb:///data/movierating_imdb_only.duckdb"
    IMDB_WEB_RAW_DIR: Path = Path("data/raw/imdb_web")
    IMDB_WEB_DELAY_SECONDS: float = 3.0
    IMDB_WEB_AUTHORIZED: bool = False

    # MLflow & API (TV4 & TV5)
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT_NAME: str = "movie-rating-2026"
    API_BASE_URL: str = "http://localhost:8000"

    @property
    def tmdb_fallback_enabled(self) -> bool:
        """Chi kich hoat TMDB fallback khi bat co va co TMDB_API_KEY hop le."""
        return self.ENABLE_TMDB_FALLBACK and bool(self.TMDB_API_KEY.strip())


settings = Settings()
