"""Короткое обучение для CI: проверяет, что обучение работает, и записывает run в GitLab.

Модель учится на небольшой части train и оценивается на validation. Качество здесь ниже, чем у
основной модели: её обучает пайплайн DVC (src/train.py).

Запуск: uv run python -m src.smoke_train
Нужны подготовленные данные (uv run dvc repro prepare) и переменные окружения
MLFLOW_TRACKING_URI и MLFLOW_TRACKING_TOKEN.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.experiments import processed_md5
from src.get_data import DATASET
from src.gitlab_mlflow import check_environment, save_model_files
from src.train import PARAMS_FILE, build_model, validate_params
from src.utils import compute_metrics

DATA_DIR = Path("data/processed")
METRICS_FILE = Path("artifacts/smoke/metrics.json")
EXPERIMENT_NAME = "kinopoisk-smoke-train"


def git_commit() -> str:
    """В CI хеш коммита передаёт GitLab, локально его сообщает git."""
    return (
        os.getenv("CI_COMMIT_SHA")
        or subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    )


def main() -> None:
    check_environment()
    config = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    params, smoke = config["train"], config["smoke"]
    validate_params(params)

    train = pd.read_json(DATA_DIR / "train.jsonl", lines=True)
    validation = pd.read_json(DATA_DIR / "validation.jsonl", lines=True)
    # Доли классов в маленькой выборке такие же, как во всём train.
    train, _ = train_test_split(
        train,
        train_size=smoke["train_rows"],
        stratify=train["label"],
        random_state=params["seed"],
    )

    in_ci = bool(os.getenv("GITLAB_CI"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"ci-{os.environ['CI_JOB_ID']}" if in_ci else "local"):
        if in_ci:
            # По этому тегу GitLab показывает на странице run ссылку на CI job.
            mlflow.set_tag("gitlab.CI_JOB_ID", os.environ["CI_JOB_ID"])
        mlflow.set_tag("git_commit", git_commit())
        mlflow.log_params(params)
        mlflow.log_params(
            {
                "dataset": DATASET,
                "data_md5": processed_md5(Path("dvc.lock").read_text(encoding="utf-8")),
                "train_rows": len(train),
                "validation_rows": len(validation),
            }
        )

        print(f"Обучение на {len(train)} отзывах...", flush=True)
        model = build_model(params).fit(train["text"], train["label"])
        scores = compute_metrics(validation["label"], model.predict(validation["text"]))
        metrics = {f"val_{name}": value for name, value in scores.items()}
        mlflow.log_metrics(metrics)

        METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
        METRICS_FILE.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        mlflow.log_artifact(str(METRICS_FILE))
        with tempfile.TemporaryDirectory() as tmp:
            save_model_files(model, Path(tmp) / "model")
            mlflow.log_artifacts(str(Path(tmp) / "model"))
        print(f"Метрики на validation ({len(validation)} отзывов): {metrics}")

        if metrics["val_f1_macro"] < smoke["min_f1_macro"]:
            raise SystemExit(
                f"Модель не обучилась: val_f1_macro={metrics['val_f1_macro']:.3f}, "
                f"нужно не меньше {smoke['min_f1_macro']}"
            )


if __name__ == "__main__":
    main()
