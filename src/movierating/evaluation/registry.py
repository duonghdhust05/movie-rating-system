from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import mlflow
import skops.io as sio
from mlflow.tracking import MlflowClient

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS, settings
from movierating.evaluation.metrics import relative_improvement, should_promote_model

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "movie_rating_lgbm"
PRODUCTION_ALIAS = "production"
MODEL_ARTIFACT_NAME = "model"
_FORBIDDEN_LOWER = frozenset(c.lower() for c in FORBIDDEN_LEAKAGE_COLUMNS) | {"eval_num_votes"}


def find_leakage_columns(feature_names: Iterable[str]) -> list[str]:
    """Tra ve cac cot cam (hau phat hanh / nhan) lot vao ma tran X."""
    return [str(c) for c in feature_names if str(c).strip().lower() in _FORBIDDEN_LOWER]


def trusted_types_for(model: Any) -> list[str]:
    """Kieu ngoai sklearn (LightGBM, XGBoost, CatBoost...) co trong model do nhom tu train.

    MLflow 3 luu model sklearn bang skops va chan moi kieu ngoai sklearn; ta chi tin cay
    dung cac kieu xuat hien trong model vua train (khong bao gio dung cho file tai ve).
    """
    return sorted(sio.get_untrusted_types(data=sio.dumps(model)))


def setup_mlflow(experiment_name: str | None = None, tracking_uri: str | None = None) -> str:
    """Khoi tao tracking URI (mac dinh sqlite:///mlflow.db) va experiment; tra experiment_id."""
    mlflow.set_tracking_uri(tracking_uri or settings.MLFLOW_TRACKING_URI)
    experiment = mlflow.set_experiment(experiment_name or settings.MLFLOW_EXPERIMENT_NAME)
    return str(experiment.experiment_id)


def log_model_run(
    model: Any,
    params: dict[str, Any],
    metrics: dict[str, float],
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    feature_names: list[str] | None = None,
    artifacts: Mapping[str, Path] | None = None,
    tags: Mapping[str, str] | None = None,
    register: bool = True,
) -> str:
    """Log params/metrics/model len MLflow (va dang ky version neu register=True); tra run_id.

    Fail-closed: tu choi log neu `feature_names` chua cot cam (NFR-ML-02).
    """
    if feature_names is not None:
        leaked = find_leakage_columns(feature_names)
        if leaked:
            raise ValueError(f"Tu choi log model: X chua cot gay leakage {leaked}")

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.set_tags({"owner": "TV4", **dict(tags or {})})
        if feature_names is not None:
            mlflow.log_dict({"feature_names": list(feature_names)}, "feature_names.json")
        mlflow.sklearn.log_model(
            model,
            name=MODEL_ARTIFACT_NAME,
            registered_model_name=model_name if register else None,
            skops_trusted_types=trusted_types_for(model),
        )
        for _, path in (artifacts or {}).items():
            mlflow.log_artifact(str(path))
        return run.info.run_id


def _latest_version_for_run(client: MlflowClient, model_name: str, run_id: str) -> str:
    versions = client.search_model_versions(f"name='{model_name}' and run_id='{run_id}'")
    if not versions:
        raise LookupError(f"Run {run_id} chua dang ky version nao cho model '{model_name}'.")
    return str(max(int(v.version) for v in versions))


def promote_to_production(
    run_id: str,
    val_mae: float,
    baseline_mae: float,
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    leakage_ok: bool = True,
    min_improvement: float = 0.05,
    client: MlflowClient | None = None,
) -> bool:
    """Model Gate: chi gan alias `production` khi sach leakage va vuot baseline >= 5%."""
    passed = leakage_ok and should_promote_model(val_mae, baseline_mae, min_improvement)
    improvement = relative_improvement(val_mae, baseline_mae)
    if not passed:
        logger.warning(
            "model_gate_rejected run_id=%s improvement=%.4f leakage_ok=%s",
            run_id,
            improvement,
            leakage_ok,
        )
        return False

    client = client or MlflowClient()
    version = _latest_version_for_run(client, model_name, run_id)
    client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, version)
    for key, value in {
        "gate_result": "passed",
        "val_mae": f"{val_mae:.6f}",
        "baseline_mae": f"{baseline_mae:.6f}",
        "improvement": f"{improvement:.6f}",
    }.items():
        client.set_model_version_tag(model_name, version, key, value)
    logger.info(
        "model_gate_passed model=%s version=%s improvement=%.4f",
        model_name,
        version,
        improvement,
    )
    return True


def load_production_model(model_name: str = DEFAULT_MODEL_NAME) -> tuple[Any, str]:
    """Nap model alias `production` (dung cho TV5 luc startup); tra (model, version)."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, PRODUCTION_ALIAS).version
    model = mlflow.sklearn.load_model(f"models:/{model_name}@{PRODUCTION_ALIAS}")
    return model, f"{model_name}/v{version}"
