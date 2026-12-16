# Инженерные практики в ML

[![pipeline](https://gitlab.com/sf_balaba/engineering_practices_in_ml/badges/hw-6/pipeline.svg)](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines?ref=hw-6&status=success)

Последний успешный pipeline: [#3210321040](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210321040)
([все успешные](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines?ref=hw-6&status=success), новые сверху).

## Сайт проекта

**<https://engineering-practices-in-ml-c96250.gitlab.io>** — [задача и данные](https://engineering-practices-in-ml-c96250.gitlab.io/),
[установка и запуск](https://engineering-practices-in-ml-c96250.gitlab.io/setup.html), [результаты](https://engineering-practices-in-ml-c96250.gitlab.io/results.html).

[![Главная страница сайта](reports/screenshots/quarto/01_index.png)](https://engineering-practices-in-ml-c96250.gitlab.io/)

Лучшая модель определяет класс отзыва с accuracy 0.676 и macro-F1 0.671 на test.

Собрать сайт локально (Quarto установится вместе с группой `docs`):

```bash
uv run --group docs quarto render docs   # результат в docs/_site/
uv run python -m src.check_site          # проверить ссылки и изображения
```

После новых экспериментов обновите данные для сайта: `uv run python -m src.export_results`.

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
uv run pytest
uv run pre-commit run --all-files
```

Настройки Ruff и pytest — в `pyproject.toml`, хуки (ruff, ruff-format, проверка `uv.lock`,
базовые проверки файлов) — в `.pre-commit-config.yaml`. Тестам датасет не нужен.

## GitLab CI

После каждого push в [GitLab](https://gitlab.com/sf_balaba/engineering_practices_in_ml) выполняются jobs из `.gitlab-ci.yml`:

1. `lint` и `test` — те же команды ruff и pytest, что и выше;
2. `smoke-train` — короткое обучение на 1500 отзывах, только если обе проверки прошли.
   Записывает параметры, метрики и модель в
   [Model experiments](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/ml/experiments/4) и сохраняет `metrics.json` как артефакт job.
3. `pages` — собирает сайт из `docs/` и публикует его на GitLab Pages (только ветка `hw-6`).

Чтобы запустить `smoke-train` локально, создайте файл `.env` (в Git он не попадает):

```
MLFLOW_TRACKING_URI=https://gitlab.com/api/v4/projects/90407037/ml/mlflow
MLFLOW_TRACKING_TOKEN=<токен GitLab с правами на Model Registry and Experiments>
```

```bash
export UV_ENV_FILE=.env
uv run dvc repro prepare
uv run python -m src.smoke_train
```

В CI те же переменные заданы в Settings → CI/CD → Variables. Если токен создан как Protected,
`smoke-train` работает только в защищённых ветках.

### Регистрация модели

Основная модель из пайплайна DVC хранится в
[Model registry](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/ml/models/3009435), текущая версия — `0.1.0`. Новая версия:

```bash
uv run dvc repro                             # модель должна соответствовать dvc.lock
uv run python -m src.register_model 0.2.0    # нужны .env и чистое рабочее дерево Git
```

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
- [reports/hw-4.md](reports/hw-4.md) — пайплайн DVC: граф, cache, пересчёт после изменений, обработка ошибок;
- [reports/hw-5.md](reports/hw-5.md) — GitLab CI: проверки, короткое обучение, Model experiments и Model registry;
- [reports/hw-6.md](reports/hw-6.md) — сайт проекта на Quarto и GitLab Pages.
