"""Prefect flow for the hotel cancellation training pipeline.

Wraps training/train_mlflow.py so training runs as an orchestrated flow, not a
notebook or a one-off untracked script.

Modes:
  Register the committed joblib (used on first ``docker compose up``):
      python -m training.flow --register-joblib model/cancellation_model.joblib --if-empty

  Full tracked training (needs the CSV):
      python -m training.flow --data frontend/data/raw/hotel_bookings.csv

  Serve a deployment so drift-monitor (or you) can trigger a retrain:
      python -m training.flow --serve
      # then: Prefect deployment name is training-pipeline/retrain
"""

from __future__ import annotations

import argparse
import os

from prefect import flow, task

from training.train_mlflow import register_joblib, train_and_register

DEPLOYMENT_NAME = "retrain"  # full name: training-pipeline/retrain


@task(name="register-committed-model")
def register_committed_model_task(path: str, if_empty: bool = True):
    """Log the committed joblib into MLflow and set @production if needed."""
    return register_joblib(path, if_empty=if_empty)


@task(name="train-and-register")
def train_and_register_task(data_path: str, force_promote: bool = False):
    """Clean → split → train candidates → final ensemble → register in MLflow."""
    return train_and_register(data_path, force_promote=force_promote)


@flow(name="training-pipeline", log_prints=True)
def training_pipeline(
    data_path: str | None = None,
    register_joblib_path: str | None = None,
    if_empty: bool = True,
    force_promote: bool = False,
):
    """Orchestrated training pipeline.

    Prefer ``data_path`` for a full retrain. Use ``register_joblib_path`` to publish
    an already-trained model file (compose bootstrap).
    """
    if register_joblib_path:
        return register_committed_model_task(register_joblib_path, if_empty=if_empty)
    if data_path:
        return train_and_register_task(data_path, force_promote=force_promote)
    raise ValueError("Give data_path or register_joblib_path")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", help="path to hotel_bookings.csv (full training)")
    parser.add_argument(
        "--register-joblib",
        help="register an existing model file instead of training",
    )
    parser.add_argument(
        "--if-empty",
        action="store_true",
        help="with --register-joblib: only register if no production model exists",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="move @production even if the new model scores lower",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="serve the 'retrain' deployment (picked up by Prefect workers / run_deployment)",
    )
    args = parser.parse_args()

    if args.serve:
        default_data = os.environ.get(
            "TRAINING_DATA_PATH", "tests/data/hotel_bookings_sample.csv"
        )
        # Long-running process: registers training-pipeline/retrain and executes runs.
        training_pipeline.serve(
            name=DEPLOYMENT_NAME,
            tags=["training", "hotel-cancellation"],
            parameters={"data_path": default_data, "force_promote": False},
        )
        return

    if args.register_joblib:
        training_pipeline(
            register_joblib_path=args.register_joblib,
            if_empty=args.if_empty,
        )
    elif args.data:
        training_pipeline(data_path=args.data, force_promote=args.force_promote)
    else:
        parser.error("give --data, --register-joblib, or --serve")


if __name__ == "__main__":
    main()
