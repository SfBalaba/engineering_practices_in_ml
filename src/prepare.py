"""Подготовка датасета: data/raw -> data/processed.

Тексты очищаются во всех сплитах. Фильтрация строк (параметры из params.yaml)
применяется только к train, чтобы validation и test оставались одинаковыми
в разных версиях данных и метрики можно было сравнивать.
"""

from pathlib import Path

import pandas as pd
import yaml

from src.utils import clean_text

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PARAMS_FILE = Path("params.yaml")
SPLITS = ("train", "validation", "test")


def filter_train(df: pd.DataFrame, min_words: int, drop_duplicates: bool) -> pd.DataFrame:
    """Убирает слишком короткие отзывы и, если нужно, дубликаты текстов."""
    df = df[df["text"].str.split().str.len() >= min_words]
    if drop_duplicates:
        df = df.drop_duplicates(subset="text")
    return df


def main() -> None:
    params = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))["prepare"]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        df = pd.read_json(RAW_DIR / f"{split}.jsonl", lines=True)
        rows_before = len(df)
        df["text"] = df["text"].map(clean_text)
        if split == "train":
            df = filter_train(df, params["min_words"], params["drop_duplicates"])
        df.to_json(
            PROCESSED_DIR / f"{split}.jsonl", orient="records", lines=True, force_ascii=False
        )
        print(f"{split}: {rows_before} -> {len(df)} строк")


if __name__ == "__main__":
    main()
