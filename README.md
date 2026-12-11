# Инженерные практики в ML

## Задача

Классификация тональности русскоязычных отзывов (sentiment analysis, 3 класса:
0 — негативный, 1 — нейтральный, 2 — позитивный).
Модель: TF-IDF + логистическая регрессия (scikit-learn).

## Датасет

- Источник: <https://huggingface.co/datasets/ai-forever/kinopoisk-sentiment-classification>
- Лицензия: MIT
- Сплиты: train (10 500), validation (1 500), test (1 500), классы сбалансированы.

Признаки, целевая переменная и версии данных описаны в [data/README.md](data/README.md).

## Установка

Требуется [uv](https://docs.astral.sh/uv/) (Python 3.13 подтянется автоматически).
Зависимости ставятся строго из `uv.lock`:

```bash
uv sync --locked
uv run pre-commit install   # опционально: хуки при git commit
```

## Пайплайн: данные, обучение, оценка

```bash
uv run dvc repro          # весь пайплайн, ~1 минута на CPU
uv run dvc metrics show   # метрики на test
```

DVC выполняет этапы из `dvc.yaml`:

1. `get_data` — загружает датасет в `data/raw/`;
2. `prepare` — очищает и фильтрует данные в `data/processed/` (секция `prepare` в `params.yaml`);
3. `train` — обучает модель на train и сохраняет `artifacts/model.pkl` (секция `train` в `params.yaml`);
4. `evaluate` — оценивает модель на test и записывает `artifacts/metrics.json`.

Этапы, у которых не изменились код, входные данные и параметры, пропускаются. Результаты прошлых
запусков DVC хранит в run-cache, поэтому возврат к старым параметрам не требует переобучения.
Граф этапов: `uv run dvc dag`. Принудительно перезапустить всё: `uv run dvc repro -f`,
только загрузку данных: `uv run dvc repro -f get_data`.

Пока идёт `dvc repro`, не меняйте `params.yaml` и код: в `dvc.lock` запишутся параметры,
не соответствующие обученной модели.

Отдельно только загрузку можно запустить командой `uv run python -m src.get_data`.
Скрипт пересоздаёт `data/raw/` и проверяет, что все ожидаемые файлы созданы и не пусты.

Датасет публичный, токен не нужен. Если требуется токен Hugging Face, задайте его через
переменную окружения — в Git он не хранится:

```bash
export HF_TOKEN=hf_...
```

## DVC remote

Настроен локальный remote `storage` — папка `dvc-storage` рядом с репозиторием
(см. `.dvc/config`).

```bash
uv run dvc push --all-tags   # отправить данные всех версий
uv run dvc pull              # получить данные текущей версии
uv run dvc status            # сравнить рабочую копию с dvc.lock
```

> Remote локальный, поэтому после клонирования на другом компьютере `dvc pull` не сработает:
> данные нужно получить командой `uv run dvc repro`.

Версии данных помечены тегами `data-v1` и `data-v2`, переключение описано в
[data/README.md](data/README.md#версии).

## Проверка кода

```bash
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run --all-files
```

Настройки Ruff — в `pyproject.toml`, хуки (ruff, ruff-format, проверка `uv.lock`,
базовые проверки файлов) — в `.pre-commit-config.yaml`.

## Модель

Обучение и оценка входят в пайплайн (`uv run dvc repro`). Параметры модели лежат в секции
`train` файла `params.yaml`: признаки (`analyzer`, `ngram_min`, `ngram_max`, `min_df`,
`sublinear_tf`) и классификатор (`C`, `max_iter`, `seed`). Текущие значения — лучший вариант
`char-ngrams`, выбранный по **validation** в экспериментах ДЗ-3. После изменения параметра
достаточно выполнить `uv run dvc repro`: перезапустятся только `train` и `evaluate`.
`src/train.py` проверяет параметры и при ошибке останавливает пайплайн с понятным сообщением.

- `artifacts/model.pkl` — pickle `sklearn.Pipeline` (TF-IDF + LogisticRegression),
  хранится в кеше DVC;
- `artifacts/metrics.json` — только метрики на **test** (`accuracy`, `f1_macro`),
  хранится в Git. Сравнить с последним коммитом: `uv run dvc metrics diff`.

Использование модели (из корня репозитория, пайплайн принимает сырой текст):

```python
import pickle

with open("artifacts/model.pkl", "rb") as f:
    model = pickle.load(f)
print(model.predict(["Отличный фильм!"]))  # 0 — негатив, 1 — нейтрально, 2 — позитив
```

> `pickle.load` выполняет произвольный код — загружайте только собственные артефакты.

## Эксперименты (MLflow)

```bash
uv run dvc repro                      # подготовить данные
uv run python -m src.experiments      # три эксперимента, ~2 минуты
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

- Варианты: `baseline` (TF-IDF по словам + LogisticRegression), `word-bigrams`
  (добавлены биграммы слов), `char-ngrams` (символьные n-граммы 3–5).
- Все обучаются на одном train и сравниваются по `val_f1_macro` на одном validation.
  Метрики на test считаются только для выбранного варианта.
- В каждом run: параметры, метрики, модель и датасеты (train, validation); в tags — Git commit
  и md5-хеш данных `data_md5` из `dvc.lock`. Test-датасет логируется только у выбранного run.
- Запуски хранятся локально в `mlflow.db` и `mlartifacts/` (в Git не попадают).
- Скрипт требует чистого рабочего дерева Git, чтобы commit в тегах соответствовал коду.
  Для отладки есть флаг `--allow-dirty`.

## Отчёт

- [reports/hw-1.md](reports/hw-1.md) — загрузка данных, pre-commit, обучение;
- [reports/hw-2.md](reports/hw-2.md) — DVC: пайплайн, remote, версии данных;
- [reports/hw-3.md](reports/hw-3.md) — MLflow: эксперименты, артефакты запусков и моделей, таблица runs, сравнение runs;
- [reports/hw-4.md](reports/hw-4.md) — пайплайн DVC: граф, cache, пересчёт после изменений, обработка ошибок.
