"""Выгрузка результатов экспериментов из локального MLflow в CSV для сайта.

mlflow.db не хранится в Git, поэтому сайт читает docs/data/experiments.csv.
Запускать после новых экспериментов: uv run python -m src.export_results
"""

from pathlib import Path

import mlflow
import pandas as pd

from src.experiments import EXPERIMENT_NAME, EXPERIMENTS, TRACKING_URI, processed_md5

OUTPUT_FILE = Path("docs/data/experiments.csv")
PARAMS = ("analyzer", "ngram_min", "ngram_max")
METRICS = (
    "val_accuracy",
    "val_f1_macro",
    "val_f1_negative",
    "val_f1_neutral",
    "val_f1_positive",
    "train_f1_macro",
    "delta_f1_vs_baseline",
    "delta_f1_ci_low",
    "delta_f1_ci_high",
    "test_accuracy",
    "test_f1_macro",
    "n_features",
    "fit_seconds",
)
TAGS = ("git_commit", "data_md5")


def select_runs(runs: pd.DataFrame, data_md5: str) -> pd.DataFrame:
    """Оставляет последний run каждого варианта и проверяет, что их можно сравнивать."""
    runs = runs.sort_values("start_time").drop_duplicates("tags.mlflow.runName", keep="last")
    runs = runs.set_index("tags.mlflow.runName")

    missing = [name for name in EXPERIMENTS if name not in runs.index]
    if missing:
        raise SystemExit(f"В MLflow нет завершённых запусков {missing}: запустите src.experiments")
    runs = runs.loc[list(EXPERIMENTS)]

    if runs["tags.git_commit"].nunique() > 1:
        raise SystemExit("Запуски сделаны на разных коммитах, сравнивать их нельзя")
    if set(runs["tags.data_md5"]) != {data_md5}:
        raise SystemExit("Запуски сделаны не на текущей версии данных (см. dvc.lock)")
    return runs


def main() -> None:
    # Без этой проверки MLflow создал бы новую пустую базу.
    if not Path(TRACKING_URI.removeprefix("sqlite:///")).is_file():
        raise SystemExit("Нет локальной базы MLflow: сначала запустите src.experiments")
    mlflow.set_tracking_uri(TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME], filter_string="attributes.status = 'FINISHED'"
    )
    if runs.empty:
        raise SystemExit("В MLflow нет завершённых запусков: запустите src.experiments")
    runs = select_runs(runs, processed_md5(Path("dvc.lock").read_text(encoding="utf-8")))

    columns = (
        [f"params.{name}" for name in PARAMS]
        + [f"metrics.{name}" for name in METRICS]
        + [f"tags.{name}" for name in TAGS]
    )
    result = runs[columns].rename(columns=lambda name: name.split(".", 1)[1])
    result["n_features"] = result["n_features"].astype(int)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.round(6).to_csv(OUTPUT_FILE, index_label="run", lineterminator="\n")
    print(f"{OUTPUT_FILE}: {len(result)} запуска")


if __name__ == "__main__":
    main()
