"""Общий код для записи в GitLab через клиент MLflow."""

import os
from pathlib import Path

import cloudpickle
import mlflow.sklearn
import sklearn
from sklearn.pipeline import Pipeline

import src.utils


def check_environment() -> None:
    """Без этих переменных MLflow молча записал бы результат в локальный файл, а не в GitLab."""
    missing = [
        name for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_TOKEN") if not os.getenv(name)
    ]
    if missing:
        raise SystemExit(f"Не заданы переменные окружения: {', '.join(missing)}")


def save_model_files(model: Pipeline, path: Path) -> None:
    """Сохраняет модель в формате MLflow в папку path.

    Файлы затем записываются через log_artifacts: mlflow.sklearn.log_model из MLflow 3
    GitLab не поддерживает.
    """
    # clean_text сохраняется внутри model.pkl, поэтому модель загружается без кода проекта.
    cloudpickle.register_pickle_by_value(src.utils)
    mlflow.sklearn.save_model(
        model,
        path,
        serialization_format="cloudpickle",
        pip_requirements=[
            f"scikit-learn=={sklearn.__version__}",
            f"cloudpickle=={cloudpickle.__version__}",
        ],
    )
