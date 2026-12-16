"""Тесты подготовки данных. Работают на маленьких примерах, датасет не нужен."""

import pandas as pd
import pytest

from src import prepare
from src.utils import clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ещё ЛУЧШЕ!!!", "еще лучше"),
        ("<br>Смотреть</br> тут: https://kino.ru/film?id=1", "смотреть тут"),
        ("  много \n\t пробелов  ", "много пробелов"),
    ],
    ids=["case-and-punctuation", "html-and-url", "spaces"],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_prepare_filters_only_train(tmp_path, monkeypatch):
    """Короткие отзывы и дубликаты удаляются из train, но validation и test не меняются."""
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"
    raw_dir.mkdir()
    params_file = tmp_path / "params.yaml"
    params_file.write_text("prepare: {min_words: 3, drop_duplicates: true}", encoding="utf-8")

    rows = pd.DataFrame(
        {
            # Второй текст совпадает с первым только после очистки, третий слишком короткий.
            "text": ["Очень хороший фильм", "очень хороший фильм!", "Плохо", "Скучный и длинный"],
            "label": [2, 2, 0, 0],
        }
    )
    for split in prepare.SPLITS:
        rows.to_json(raw_dir / f"{split}.jsonl", orient="records", lines=True, force_ascii=False)

    monkeypatch.setattr(prepare, "RAW_DIR", raw_dir)
    monkeypatch.setattr(prepare, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(prepare, "PARAMS_FILE", params_file)
    prepare.main()

    result = {s: pd.read_json(processed_dir / f"{s}.jsonl", lines=True) for s in prepare.SPLITS}
    assert result["train"]["text"].tolist() == ["очень хороший фильм", "скучный и длинный"]
    assert result["train"]["label"].tolist() == [2, 0]
    assert len(result["validation"]) == len(rows)
    assert len(result["test"]) == len(rows)
