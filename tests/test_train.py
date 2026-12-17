"""Тесты обучения: проверка параметров и обучение модели на маленьком примере."""

import pickle

import numpy as np
import pytest
import yaml

from src.train import PARAMS_FILE, build_model, validate_params

PARAMS = {
    "analyzer": "char_wb",
    "ngram_min": 2,
    "ngram_max": 3,
    "min_df": 1,
    "sublinear_tf": True,
    "C": 10.0,
    "max_iter": 200,
    "seed": 42,
}
TEXTS = ["ужасный скучный фильм", "обычный средний фильм", "прекрасный чудесный фильм"] * 3
LABELS = [0, 1, 2] * 3


def test_project_params_are_valid():
    validate_params(yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))["train"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"C": -1}, "C должен быть > 0"),
        ({"ngram_min": 5}, "ngram_min <= ngram_max"),
        ({"analyzer": "слова"}, "analyzer должен быть"),
    ],
    ids=["negative-C", "ngram-range", "unknown-analyzer"],
)
def test_invalid_params_stop_training(change, message):
    with pytest.raises(SystemExit, match=message):
        validate_params({**PARAMS, **change})


def test_missing_param_stops_training():
    params = {name: value for name, value in PARAMS.items() if name != "C"}
    with pytest.raises(SystemExit, match="нет параметров"):
        validate_params(params)


def test_model_learns_and_survives_pickle():
    """Модель различает три класса и не меняется после сохранения."""
    model = build_model(PARAMS).fit(TEXTS, LABELS)
    restored = pickle.loads(pickle.dumps(model))

    assert model.predict(TEXTS).tolist() == LABELS
    np.testing.assert_allclose(restored.predict_proba(TEXTS), model.predict_proba(TEXTS))


def test_model_accepts_raw_text():
    """Очистка встроена в модель: сырой и очищенный текст дают одинаковый ответ."""
    model = build_model(PARAMS).fit(TEXTS, LABELS)
    raw = ["<b>УЖАСНЫЙ</b>, скучный фильм!!!"]
    cleaned = ["ужасный скучный фильм"]

    np.testing.assert_allclose(model.predict_proba(raw), model.predict_proba(cleaned))
