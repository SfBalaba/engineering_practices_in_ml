"""Эксперименты в локальном MLflow: baseline и два изменения модели.

Все варианты обучаются на одном train и сравниваются на одном validation.
Модель выбирается по val_f1_macro; метрики на test считаются только для выбранной.

Запуск: uv run python -m src.experiments
UI:     uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.utils import clean_text, compute_metrics

DATA_DIR = Path("data/processed")
TRACKING_URI = "sqlite:///mlflow.db"
ARTIFACTS_DIR = Path("mlartifacts")
EXPERIMENT_NAME = "kinopoisk-sentiment"
SEED = 42
N_BOOTSTRAP = 1000

BASELINE_PARAMS = {
    "analyzer": "word",
    "ngram_min": 1,
    "ngram_max": 1,
    "min_df": 2,
    "sublinear_tf": True,
    "C": 1.0,
    "max_iter": 1000,
    "seed": SEED,
}

# Каждый вариант отличается от baseline только перечисленными параметрами.
EXPERIMENTS = {
    "baseline": {},
    "word-bigrams": {"ngram_max": 2},
    "char-ngrams": {"analyzer": "char_wb", "ngram_min": 3, "ngram_max": 5},
}


def run_command(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def processed_md5(lock_text: str) -> str:
    outs = yaml.safe_load(lock_text)["stages"]["prepare"]["outs"]
    return next(out["md5"] for out in outs if out["path"] == str(DATA_DIR))


def get_data_version() -> dict[str, str]:
    """Версия данных: хеш data/processed из dvc.lock и соответствующий ему тег data-*."""
    status = json.loads(run_command(sys.executable, "-m", "dvc", "status", "--json"))
    if status:
        raise SystemExit(f"Данные не соответствуют dvc.lock, выполните: uv run dvc repro\n{status}")

    md5 = processed_md5(Path("dvc.lock").read_text(encoding="utf-8"))
    matching = [
        tag
        for tag in run_command("git", "tag", "--list", "data-*").splitlines()
        if processed_md5(run_command("git", "show", f"{tag}:dvc.lock")) == md5
    ]
    return {"data_version": ",".join(matching) or "untagged", "data_md5": md5}


def get_git_info(allow_dirty: bool) -> dict[str, str]:
    dirty = bool(run_command("git", "status", "--porcelain"))
    if dirty and not allow_dirty:
        raise SystemExit(
            "Есть незакоммиченные изменения: Git commit в тегах не описывал бы код запуска.\n"
            "Сделайте commit или запустите с --allow-dirty (только для отладки)."
        )
    return {"git_commit": run_command("git", "rev-parse", "HEAD"), "git_dirty": str(dirty).lower()}


def load_split(name: str) -> pd.DataFrame:
    return pd.read_json(DATA_DIR / f"{name}.jsonl", lines=True)


def build_model(params: dict) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer=params["analyzer"],
                    ngram_range=(params["ngram_min"], params["ngram_max"]),
                    min_df=params["min_df"],
                    sublinear_tf=params["sublinear_tf"],
                    # Для analyzer="word" и "char_wb" одинаково очищает сырой текст.
                    preprocessor=clean_text,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=params["C"], max_iter=params["max_iter"], random_state=params["seed"]
                ),
            ),
        ]
    )


def bootstrap_delta(y_true, baseline_pred, pred) -> tuple[float, float]:
    """95% интервал разности macro-F1 с baseline (парный bootstrap по validation)."""
    rng = np.random.default_rng(SEED)
    y_true, baseline_pred, pred = map(np.asarray, (y_true, baseline_pred, pred))
    deltas = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y_true), len(y_true))
        deltas.append(
            f1_score(y_true[idx], pred[idx], average="macro")
            - f1_score(y_true[idx], baseline_pred[idx], average="macro")
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-dirty", action="store_true", help="запуск без commit (отладка)")
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    tags = {**get_git_info(args.allow_dirty), **get_data_version()}
    tags["suite_id"] = datetime.now().strftime("%Y%m%d-%H%M%S")

    mlflow.set_tracking_uri(args.tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=args.artifacts_dir.resolve().as_uri()
        )
    mlflow.set_experiment(EXPERIMENT_NAME)

    train, val, test = (load_split(s) for s in ("train", "validation", "test"))
    results, models, baseline_pred = {}, {}, None

    for name, changes in EXPERIMENTS.items():
        params = {**BASELINE_PARAMS, **changes}
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(
                {
                    **tags,
                    "change_vs_baseline": json.dumps(changes) if changes else "нет (baseline)",
                    "selected": "false",
                }
            )
            mlflow.log_params({**params, "n_train": len(train), "n_validation": len(val)})

            started = time.time()
            model = build_model(params).fit(train["text"], train["label"])
            fit_seconds = time.time() - started

            pred = model.predict(val["text"])
            if baseline_pred is None:
                baseline_pred = pred
            val_metrics = compute_metrics(val["label"], pred)
            per_class = f1_score(val["label"], pred, average=None)
            metrics = {
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_f1_negative": per_class[0],
                "val_f1_neutral": per_class[1],
                "val_f1_positive": per_class[2],
                "train_f1_macro": compute_metrics(train["label"], model.predict(train["text"]))[
                    "f1_macro"
                ],
                "n_features": len(model["tfidf"].vocabulary_),
                "fit_seconds": fit_seconds,
            }
            if changes:
                low, high = bootstrap_delta(val["label"], baseline_pred, pred)
                base_f1 = results["baseline"]["val_f1_macro"]
                metrics["delta_f1_vs_baseline"] = metrics["val_f1_macro"] - base_f1
                metrics["delta_f1_ci_low"] = low
                metrics["delta_f1_ci_high"] = high
            mlflow.log_metrics(metrics)

            mlflow.log_artifact("dvc.lock")
            mlflow.log_artifact("params.yaml")
            mlflow.sklearn.log_model(
                model, name="model", serialization_format="cloudpickle", code_paths=["src"]
            )

        results[name] = metrics
        models[name] = (run.info.run_id, model)
        print(f"{name}: val_f1_macro={metrics['val_f1_macro']:.4f}")

    # Выбор по validation; test используется только для выбранного варианта.
    best = max(results, key=lambda name: results[name]["val_f1_macro"])
    run_id, model = models[best]
    test_metrics = compute_metrics(test["label"], model.predict(test["text"]))
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("selected", "true")
        mlflow.log_param("n_test", len(test))
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})

    print()
    print(pd.DataFrame(results).T.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nВыбран вариант: {best}, run_id={run_id}")
    print(f"Test метрики выбранного варианта: {json.dumps(test_metrics)}")
    print(f"Теги запусков: {json.dumps(tags)}")


if __name__ == "__main__":
    main()
