"""Tier 1 Unit Tests: log_handover_run (Model Gate cho goi PyTorch TV3) va occlusion XAI (TV4)."""

import json
from pathlib import Path

import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from movierating.evaluation.registry import (
    PRODUCTION_ALIAS,
    log_handover_run,
    setup_mlflow,
)
from movierating.evaluation.xai import occlusion_importance, plot_global_importance

pytestmark = [pytest.mark.unit, pytest.mark.tv4]
MODEL_NAME = "tv4_unit_handover"


def _fake_handover(tmp_path: Path, features: list[str]) -> Path:
    handover = tmp_path / "IMDb_Model_Handover"
    handover.mkdir()
    (handover / "E02_Jina_TabM.pt").write_bytes(b"fake-weights")
    (handover / "selected_features.json").write_text(json.dumps(features), encoding="utf-8")
    return handover


@pytest.fixture()
def mlflow_db(tmp_path: Path) -> None:
    setup_mlflow("tv4-unit", tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")


def test_handover_promoted_when_gate_passes(tmp_path: Path, mlflow_db: None) -> None:
    handover = _fake_handover(tmp_path, ["runtime_minutes", "director_age"])
    result = log_handover_run(
        handover,
        "E02_Jina_TabM",
        {},
        {"val_mae": 0.76},
        val_mae=0.76,
        baseline_mae=1.10,
        model_name=MODEL_NAME,
    )
    assert result["promoted"] is True
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)
    assert version.run_id == result["run_id"]
    artifacts = [a.path for a in MlflowClient().list_artifacts(result["run_id"], "handover")]
    assert "handover/E02_Jina_TabM.pt" in artifacts


def test_handover_not_promoted_below_five_percent(tmp_path: Path, mlflow_db: None) -> None:
    handover = _fake_handover(tmp_path, ["runtime_minutes"])
    result = log_handover_run(
        handover,
        "E02_Jina_TabM",
        {},
        {},
        val_mae=1.07,
        baseline_mae=1.10,
        model_name=MODEL_NAME,
    )
    assert result["promoted"] is False
    with pytest.raises(Exception):  # noqa: B017 - alias chua ton tai
        MlflowClient().get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)


def test_handover_refuses_leaky_features(tmp_path: Path, mlflow_db: None) -> None:
    handover = _fake_handover(tmp_path, ["runtime_minutes", "eval_num_votes"])
    with pytest.raises(ValueError, match="leakage"):
        log_handover_run(
            handover,
            "E02_Jina_TabM",
            {},
            {},
            val_mae=0.5,
            baseline_mae=1.1,
            model_name=MODEL_NAME,
        )


def test_handover_missing_weights_fails_closed(tmp_path: Path, mlflow_db: None) -> None:
    handover = _fake_handover(tmp_path, ["runtime_minutes"])
    with pytest.raises(FileNotFoundError):
        log_handover_run(handover, "E01_TabM", {}, {}, val_mae=0.5, baseline_mae=1.1)


def test_occlusion_importance_ranks_true_signal_first(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (500, 4)).astype(np.float32)

    def predict(m: np.ndarray) -> np.ndarray:
        return 6.0 + 1.0 * m[:, 0] + 0.2 * m[:, 1]  # cot 2, 3 khong anh huong

    groups = {"strong": ([0], 0.0), "weak": ([1], 0.0), "text_block": ([2, 3], 0.0)}
    y = predict(X)
    imp = occlusion_importance(predict, X, groups, y_true=y)
    assert imp["feature"].tolist() == ["strong", "weak", "text_block"]
    assert imp.loc[2, "mean_abs_delta"] == pytest.approx(0.0)
    assert imp.loc[0, "mae_increase"] > 0
    png = plot_global_importance(imp, tmp_path / "shap_summary.png")
    assert png.is_file() and png.stat().st_size > 0
