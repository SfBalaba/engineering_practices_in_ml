"""Регистрация модели из пайплайна DVC в GitLab Model registry.

Запуск: uv run python -m src.register_model 0.1.0
Нужны актуальный пайплайн (uv run dvc repro), чистое рабочее дерево Git и переменные окружения
MLFLOW_TRACKING_URI и MLFLOW_TRACKING_TOKEN.
"""

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from src.evaluate import METRICS_FILE, MODEL_FILE
from src.experiments import DATA_DIR, get_data_md5, get_git_commit
from src.get_data import DATASET
from src.gitlab_mlflow import check_environment, save_model_files
from src.train import PARAMS_FILE
from src.utils import compute_metrics

MODEL_NAME = "kinopoisk-sentiment"
MODEL_DESCRIPTION = (
    "Тональность русскоязычных отзывов о фильмах: 0 — негативный, 1 — нейтральный, "
    "2 — позитивный. TF-IDF + логистическая регрессия (scikit-learn)."
)
VERSION_DESCRIPTION = """\
Лучшая модель экспериментов ДЗ-3: TF-IDF по символьным n-граммам ({analyzer}, \
{ngram_min}–{ngram_max}) + логистическая регрессия. Выбрана по macro-F1 на validation.

**Датасет:** [{dataset}](https://huggingface.co/datasets/{dataset}) — отзывы Kinopoisk, \
3 сбалансированных класса, лицензия MIT.

- размер train после подготовки: {train_rows} (удалены дубликаты и отзывы короче \
{min_words} слов);
- размер validation: {validation_rows}, test: {test_rows} (строки не удалялись);
- версия данных (md5 `data/processed` в `dvc.lock`): `{data_md5}`.

**Метрики:** test accuracy {test_accuracy:.4f}, test macro-F1 {test_f1_macro:.4f}, \
validation macro-F1 {val_f1_macro:.4f}.

**Git commit:** `{git_commit}`
"""


def create_version(client: MlflowClient, version: str, description: str) -> ModelVersion:
    """Создаёт модель (если её ещё нет) и пустую версию в ней."""
    try:
        client.create_registered_model(MODEL_NAME, description=MODEL_DESCRIPTION)
    except MlflowException as e:
        if e.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    # Номер версии GitLab берёт из тега gitlab.version, а source не использует.
    return client.create_model_version(
        MODEL_NAME,
        source=version,
        description=description,
        tags={"gitlab.version": version},
        await_creation_for=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="семантическая версия, например 0.1.0")
    version = parser.parse_args().version

    check_environment()
    # Проверяют, что модель, метрики, данные и код соответствуют коммиту.
    git_commit = get_git_commit(allow_dirty=False)
    data_md5 = get_data_md5()

    config = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    data = {
        name: pd.read_json(DATA_DIR / f"{name}.jsonl", lines=True)
        for name in ("train", "validation", "test")
    }
    with MODEL_FILE.open("rb") as f:
        model = pickle.load(f)

    validation = data["validation"]
    val_scores = compute_metrics(validation["label"], model.predict(validation["text"]))
    test_scores = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    metrics = {f"test_{name}": value for name, value in test_scores.items()}
    metrics |= {f"val_{name}": value for name, value in val_scores.items()}
    info = {
        "dataset": DATASET,
        "data_md5": data_md5,
        "git_commit": git_commit,
        **{f"{name}_rows": len(df) for name, df in data.items()},
    }
    params = {**config["train"], **config["prepare"], **info}

    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmp:
        # Файлы готовятся до создания версии, чтобы ошибка здесь не оставила пустую версию.
        path = Path(tmp) / "model"
        save_model_files(model, path)

        description = VERSION_DESCRIPTION.format(**params, **metrics)
        model_version = create_version(client, version, description)
        # У каждой версии в GitLab есть свой run: параметры, метрики и файлы пишутся в него.
        run_id = model_version.run_id
        print(f"Создана версия {MODEL_NAME} {version}", flush=True)
        for name, value in params.items():
            client.log_param(run_id, name, value)
        for name, value in metrics.items():
            client.log_metric(run_id, name, value)
        client.log_artifacts(run_id, str(path))
        client.log_artifact(run_id, str(METRICS_FILE))
    print(f"Метрики: {metrics}")

    # Модель из registry должна отвечать так же, как локальная.
    sample = data["test"]["text"].head(100)
    # В model_version.version GitLab возвращает внутренний номер, а не 0.1.0.
    restored = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{model_version.version}")
    if (restored.predict(sample) != model.predict(sample)).any():
        raise SystemExit("Модель из registry отвечает не так, как локальная")
    print("Модель скачана из registry, ответы совпадают с локальной")


if __name__ == "__main__":
    main()
