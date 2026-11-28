"""Quan ly MLflow Tracking va Model Registry (Owner: TV4)."""

from typing import Any


def setup_mlflow(experiment_name: str | None = None) -> None:
    """Khoi tao MLflow tracking URI va experiment."""
    raise NotImplementedError("TODO(TV4): Cai dat setup_mlflow")


def log_model_run(
    model: Any,
    params: dict[str, Any],
    metrics: dict[str, float],
    model_name: str = "movie_rating_lgbm",
) -> str:
    """Log run len MLflow va tra ve run_id."""
    raise NotImplementedError("TODO(TV4): Cai dat log_model_run")


def promote_to_production(
    run_id: str,
    val_mae: float,
    baseline_mae: float,
    model_name: str = "movie_rating_lgbm",
) -> bool:
    """Model Gate: chi gan alias Production neu vuot baseline it nhat 5%."""
    raise NotImplementedError("TODO(TV4): Cai dat promote_to_production")
