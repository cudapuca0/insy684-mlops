"""Prefect training flow wiring (skips if Prefect is not installed)."""

import pytest

prefect = pytest.importorskip("prefect")

from training.flow import DEPLOYMENT_NAME, training_pipeline  # noqa: E402


def test_flow_has_expected_name_and_deployment_slug():
    assert training_pipeline.name == "training-pipeline"
    assert DEPLOYMENT_NAME == "retrain"
    # drift-monitor triggers this full name
    assert f"{training_pipeline.name}/{DEPLOYMENT_NAME}" == "training-pipeline/retrain"


def test_flow_requires_an_input():
    with pytest.raises(ValueError, match="data_path or register_joblib_path"):
        training_pipeline()
