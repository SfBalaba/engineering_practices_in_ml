# Отчёт по ДЗ-4: пайплайн DVC

Задача — классификация тональности отзывов Kinopoisk (3 класса), модель TF-IDF + LogisticRegression.
Загрузка данных, подготовка, обучение и оценка объединены в один пайплайн DVC
([dvc.yaml](../dvc.yaml)). Параметры подготовки и модели вынесены в [params.yaml](../params.yaml).

## Воспроизведение

```bash
uv sync --locked
uv run dvc repro          # get_data → prepare → train → evaluate
uv run dvc dag            # граф этапов
uv run dvc metrics show   # метрики на test
```

## Граф пайплайна

<img src="screenshots/dvc_pipeline/00_dag_pipeline.png">

Рёбра графа DVC строит сам: если выход одного этапа указан во входах (`deps`) другого,
между ними появляется связь. У `evaluate` два входящих ребра: из `prepare` (данные `test.jsonl`)
и из `train` (модель).

| Этап | Команда | Входы (`deps`) | Параметры | Выходы |
|---|---|---|---|---|
| `get_data` | `python -m src.get_data` | `src/get_data.py` | — | `data/raw/` |
| `prepare` | `python -m src.prepare` | `src/prepare.py`, `src/utils.py`, `data/raw/` | `prepare.*` | `data/processed/` |
| `train` | `python -m src.train` | `src/train.py`, `src/utils.py`, `data/processed/train.jsonl` | `train.*` | `artifacts/model.pkl` |
| `evaluate` | `python -m src.evaluate` | `src/evaluate.py`, `src/utils.py`, `artifacts/model.pkl`, `data/processed/test.jsonl` | — | `artifacts/metrics.json` (метрика) |

Решения:

- В `train` и `evaluate` указаны не вся папка `data/processed/`, а только нужные им файлы.
  Поэтому `train` не зависит от test, а `evaluate` — от train. Validation в пайплайне не используется:
  гиперпараметры выбраны на нём в экспериментах ДЗ-3 (вариант `char-ngrams`).
- `artifacts/metrics.json` объявлен как метрика с `cache: false`: файл маленький и хранится в Git,
  поэтому работают `dvc metrics show` и `dvc metrics diff`. Модель и данные хранятся в кеше DVC
  и в remote, а в Git попадают только их хеши в `dvc.lock`.
- Хеши всех входов, параметров и выходов после каждого запуска записываются в [dvc.lock](../dvc.lock).
  При следующем `dvc repro` DVC сравнивает их с текущими и запускает только изменившиеся этапы
  и всё, что от них зависит.

## Конфигурация

```yaml
prepare:
  min_words: 20          # минимальное число слов в отзыве (только train)
  drop_duplicates: true  # удалять повторяющиеся тексты (только train)

train:
  analyzer: char_wb      # символьные n-граммы
  ngram_min: 3
  ngram_max: 5
  min_df: 2
  sublinear_tf: true
  C: 1.0                 # чем больше C, тем слабее регуляризация
  max_iter: 1000
  seed: 42
```

[src/train.py](../src/train.py) читает секцию `train` и передаёт значения в `TfidfVectorizer` и
`LogisticRegression` (`build_model`). Значений по умолчанию в коде нет: если параметра нет
в YAML, обучение завершается с ошибкой. Ту же `build_model` использует
[src/experiments.py](../src/experiments.py), поэтому модель в пайплайне и в экспериментах ДЗ-3
собирается одинаково. Каждый этап зависит только от своей секции (`params: [prepare]`,
`params: [train]`), так что изменение параметра модели не перезапускает подготовку данных.

Что параметры действительно влияют на обучение, видно по результатам ниже: при `C: 3.0` и при
`min_words: 30` метрики на test меняются.

## Первый запуск и запуск из cache

`dvc repro -f` принудительно выполняет все этапы. Сразу после него обычный `dvc repro` ничего
не перезапускает: все этапы `didn't change, skipping`, команда выполняется за 0.5 с
(обучение само по себе занимает ~26 с).

![Первый запуск и повторный запуск без изменений](screenshots/dvc_pipeline/01_first_run_and_cache.png)

После коммита и `dvc push` пайплайн по-прежнему актуален:

![dvc repro после коммита](screenshots/dvc_pipeline/02_cache_after_commit.png)

Результат на test: accuracy 0.676, f1_macro 0.6709 — совпадает с вариантом `char-ngrams` из ДЗ-3.

## Пересчёт после изменения параметра модели

Меняем в `params.yaml` `train.C: 1.0 → 3.0`. `get_data` и `prepare` пропускаются,
`train` переобучается. После этого DVC видит, что `evaluate` с такой же моделью уже
запускался раньше, и восстанавливает его результат из run-cache
(`is cached - skipping run, checking out outputs`). `dvc params diff` и `dvc metrics diff`
показывают, что изменилось:

![Изменение C: перезапуск train и evaluate](screenshots/dvc_pipeline/03_change_C.png)

| C | accuracy | f1_macro |
|---|---|---|
| 1.0 | 0.676 | 0.6709 |
| 3.0 | 0.6687 | 0.6650 |

При возврате `C: 1.0` модель не обучается заново: DVC находит в run-cache результат запуска
с теми же входами и параметрами и берёт модель из кеша (`Stage 'train' is cached`,
см. конец скриншота в разделе «Обработка ошибок»).

## Пересчёт после изменения данных

Меняем параметр подготовки `prepare.min_words: 20 → 30`. Перезапускаются `prepare`
(в train остаётся 10 404 строки вместо 10 473), `train` и `evaluate`. `get_data` пропускается,
потому что его входы не менялись.

![Изменение min_words: перезапуск prepare, train, evaluate](screenshots/dvc_pipeline/05_change_min_words.png)

| min_words | строк в train | accuracy | f1_macro |
|---|---|---|---|
| 20 | 10 473 | 0.676 | 0.6709 |
| 30 | 10 404 | 0.6713 | 0.6652 |

После возврата `min_words: 20` все три этапа восстанавливаются из run-cache без вычислений:

![Возврат min_words: всё из cache](screenshots/dvc_pipeline/06_min_words_back_cache.png)

Изменение только кода этапа работает так же. Если поменять `src/evaluate.py`, перезапустится
только `evaluate`. Если поменять `src/train.py` так, что модель не изменится
(например, текст сообщения), `train` перезапустится, а `evaluate` будет пропущен:
хеш `model.pkl` остался прежним.

## Обработка ошибок

`src/train.py` проверяет параметры до обучения: все ли они есть в секции `train` и допустимы ли
значения (`analyzer` из `word/char/char_wb`, `1 <= ngram_min <= ngram_max`, `min_df >= 1`,
`C > 0`, `max_iter >= 1`). При ошибке скрипт печатает понятное сообщение и завершается
с кодом 1.

Задаём `C: -1`:

![Ошибка в параметрах останавливает пайплайн](screenshots/dvc_pipeline/04_error_and_recover.png)

- В логе видны параметры этапа, причина (`C должен быть > 0, получено -1.0`) и этап,
  на котором остановился DVC (`ERROR: failed to reproduce 'train' ... exited with 1`).
- Зависимый `evaluate` не запускается.
- DVC удаляет выходы этапа перед запуском, поэтому старой модели, не соответствующей
  `params.yaml`, на диске не остаётся. `dvc status` показывает, что `train` и `evaluate`
  не актуальны. `dvc.lock` не обновляется.
- После исправления (`C: 1.0`) `dvc repro` восстанавливает модель из run-cache без обучения.

Опечатка в имени параметра (например, `c:` вместо `C:`) даёт ошибку
`в секции train нет параметров ['C']`.

## Наблюдения

- Нельзя менять `params.yaml` или код, пока идёт `dvc repro`. DVC читает параметры для
  `dvc.lock` в конце этапа. Если файл поменяли во время обучения, в `dvc.lock` и run-cache
  записывается модель, обученная со старыми значениями, а `dvc status` считает её актуальной.
  Такое произошло во время работы. Исправили так: вернули `dvc.lock` из Git, удалили
  ошибочную запись run-cache и выполнили `dvc checkout`.
- Run-cache хранит результаты всех прошлых запусков, а не только последнего. Поэтому
  возврат к прежним параметрам (или переключение на старый коммит) не требует переобучения.
