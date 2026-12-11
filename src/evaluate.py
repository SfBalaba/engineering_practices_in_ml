"""Оценка модели: artifacts/model.pkl + data/processed/test.jsonl -> artifacts/metrics.json."""

import json
import pickle
from pathlib import Path

import pandas as pd

from src.utils import compute_metrics

MODEL_FILE = Path("artifacts/model.pkl")
TEST_FILE = Path("data/processed/test.jsonl")
METRICS_FILE = Path("artifacts/metrics.json")


def main() -> None:
    with MODEL_FILE.open("rb") as f:
        model = pickle.load(f)
    test = pd.read_json(TEST_FILE, lines=True)

    metrics = compute_metrics(test["label"], model.predict(test["text"]))

    METRICS_FILE.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Метрики на test ({len(test)} отзывов): {metrics}")


if __name__ == "__main__":
    main()
