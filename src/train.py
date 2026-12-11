"""Обучение модели: data/processed/train.jsonl -> artifacts/model.pkl.

Параметры модели читаются из секции train файла params.yaml.
"""

import pickle
import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.utils import clean_text

PARAMS_FILE = Path("params.yaml")
TRAIN_FILE = Path("data/processed/train.jsonl")
MODEL_FILE = Path("artifacts/model.pkl")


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
                    # Позволяет подавать в сохранённую модель сырой текст.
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


def main() -> None:
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))["train"]
    train = pd.read_json(TRAIN_FILE, lines=True)
    print(f"Параметры: {params}")
    print(f"Обучение на {len(train)} отзывах...")

    started = time.time()
    model = build_model(params).fit(train["text"], train["label"])

    MODEL_FILE.parent.mkdir(exist_ok=True)
    with MODEL_FILE.open("wb") as f:
        pickle.dump(model, f)
    print(f"Признаков: {len(model['tfidf'].vocabulary_)}, время: {time.time() - started:.0f} с")
    print(f"Модель сохранена в {MODEL_FILE}")


if __name__ == "__main__":
    main()
