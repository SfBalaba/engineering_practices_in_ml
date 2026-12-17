# Отчёт по ДЗ-5: GitLab CI, Model experiments и Model registry

После каждого push GitLab CI проверяет код, запускает тесты и короткое обучение на датасете
Kinopoisk. Результат обучения записывается в GitLab Model experiments. Лучшая модель
зарегистрирована в GitLab Model registry как версия `0.1.0`.

| Что | Ссылка |
|---|---|
| Проект в GitLab, ветка `hw-5` | [sf_balaba/engineering_practices_in_ml](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/tree/hw-5) |
| Успешный pipeline | [#3210026939](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210026939) |
| Run, записанный из CI | [kinopoisk-smoke-train / Run 7](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/ml/candidates/7) |
| CI job этого run | [smoke-train #19056734817](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/jobs/19056734817) |
| Версия модели | [kinopoisk-sentiment 0.1.0](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/ml/models/3009435/versions/3028529) |

Страницы открываются без входа в GitLab. Исключение — ссылка на CI job на странице run:
GitLab показывает её только вошедшим пользователям, поэтому она есть на скриншоте ниже.

## Структура pipeline

```mermaid
flowchart LR
    lint --> smoke-train
    test --> smoke-train
    secret_detection
```

| Job | Stage | Команды | Что проверяет |
|---|---|---|---|
| `lint` | check | `uv run ruff check .`<br>`uv run ruff format --check .` | ошибки и форматирование кода |
| `test` | check | `uv run pytest` | подготовку данных и обучение на маленьких примерах |
| `secret_detection` | check | шаблон GitLab | нет ли в репозитории токенов; pipeline не останавливает |
| `smoke-train` | train | `uv run dvc repro prepare`<br>`uv run python -m src.smoke_train` | обучение на настоящих данных и запись в GitLab |

В [.gitlab-ci.yml](../.gitlab-ci.yml) у `smoke-train` указано `needs: [lint, test]`, поэтому
обучение начинается только после успеха обеих проверок.

![Успешный pipeline](screenshots/gitlab/01_pipeline_success.png)

Jobs выполняет собственный GitLab Runner в Docker: каждый job получает новый контейнер и
клон репозитория.

## Тесты

11 тестов, датасет для них не нужен: они создают несколько строк сами.

- [tests/test_data.py](../tests/test_data.py) — очистка текста; короткие отзывы и дубликаты
  удаляются только из train, а validation и test не меняются. Иначе метрики на разных версиях
  данных нельзя было бы сравнивать.
- [tests/test_train.py](../tests/test_train.py) — `params.yaml` корректен; неверные параметры
  останавливают обучение; модель различает три класса, не меняется после сохранения и
  принимает сырой текст.

## Quality gate

Проверка сделана в ветке `demo-quality-gate`: две ошибки по очереди, затем исправление.

| Изменение | lint | test | smoke-train | Pipeline |
|---|---|---|---|---|
| Лишний `import os` в `src/utils.py` | ❌ | ✅ | не запускался | [упал](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210099202) |
| Фильтр применяется ко всем сплитам в `src/prepare.py` | ✅ | ❌ | не запускался | [упал](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210108055) |
| Код исправлен, но `smoke-train` не получил токен | ✅ | ✅ | ❌ | [упал](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210114128) |
| Ветка получила доступ к токену | ✅ | ✅ | ✅ | [прошёл](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210150862) |

Вторую ошибку линтер не заметил: код написан правильно, но работает неверно. Её нашёл тест.

![Ошибка линтера: обучение не запускалось](screenshots/gitlab/02_lint_failed.png)

![Ошибка теста: обучение не запускалось](screenshots/gitlab/03_test_failed.png)

Третий случай не планировался. `MLFLOW_TRACKING_TOKEN` доступен только защищённым веткам, а
`demo-quality-gate` такой не была. [src/smoke_train.py](../src/smoke_train.py) проверяет
переменные до обучения и остановился с сообщением
`Не заданы переменные окружения: MLFLOW_TRACKING_TOKEN`. Без этой проверки MLflow записал бы run
в локальный файл контейнера, а job остался бы зелёным. После защиты ветки новый pipeline прошёл:

![Pipeline после исправления](screenshots/gitlab/04_pipeline_fixed.png)

## Короткое обучение и Model experiments

`smoke-train` скачивает датасет, готовит его теми же этапами DVC, обучает модель на 1500 отзывах
из train с параметрами из [params.yaml](../params.yaml) и оценивает её на validation. Test здесь
не используется: он нужен только для итоговой оценки. Если macro-F1 ниже 0.45, job падает
(случайный ответ даёт около 0.33).

![Лог smoke-train и артефакт job](screenshots/gitlab/05_smoke_train_job.png)

`metrics.json` сохраняется как артефакт job. В run записываются параметры модели, датасет и md5
данных, Git commit, метрики и модель:

![Параметры run и ссылка на CI job](screenshots/gitlab/08_run_params_ci_job.png)

Раздел **CI Info** появляется благодаря тегу `gitlab.CI_JOB_ID`
([все теги run](screenshots/gitlab/07_run_metadata.png)).

![Метрики run](screenshots/gitlab/09_run_metrics.png)

![Файлы run: модель и metrics.json](screenshots/gitlab/10_run_artifacts.png)

### MLflow 3 и GitLab

GitLab поддерживает не все вызовы MLflow 3.18. Это проверено на временном эксперименте:

| Вызов | Результат | Что используется |
|---|---|---|
| параметры, метрики, теги, файлы | работает | без изменений |
| `mlflow.sklearn.log_model` | 404 | `save_model` в папку и `log_artifacts` |
| `mlflow.log_input` (датасет) | 404 | параметры `dataset` и `data_md5` |

### Доступ к GitLab

`MLFLOW_TRACKING_URI` и `MLFLOW_TRACKING_TOKEN` заданы в CI/CD Variables, токен в логах
маскируется. Локально те же переменные берутся из файла `.env`, который исключён из Git.

## Model registry

Зарегистрирована не smoke-модель, а основная: вариант `char-ngrams`, выбранный по validation в
[ДЗ-3](hw-3.md) и обученный пайплайном DVC на всём train (10 473 отзыва).

```bash
uv run python -m src.register_model 0.1.0
```

[src/register_model.py](../src/register_model.py) запускается вручную, потому что версия — это
решение, а не результат каждого push. Скрипт отказывается работать, если есть незакоммиченные
изменения или данные и модель не соответствуют `dvc.lock`. После записи он скачивает модель из
registry и сверяет её ответы с локальной:

![Регистрация модели](screenshots/gitlab/14_register_model.png)

Описание версии с датасетом, метриками и Git commit:

![Описание версии 0.1.0](screenshots/gitlab/11_model_version_card.png)

| Метрика | validation | test |
|---|---|---|
| accuracy | 0.6913 | 0.6760 |
| macro-F1 | 0.6897 | 0.6709 |

![Параметры и метрики версии](screenshots/gitlab/12_model_version_metrics.png)

![Файлы версии](screenshots/gitlab/13_model_version_files.png)

## Воспроизводимость

- **Зависимости**: локально и в CI команда `uv sync --locked` ставит версии из `uv.lock`. В CI
  задано `UV_LOCKED=1`: если `uv.lock` не соответствует `pyproject.toml`, job упадёт.
- **Инструменты**: версия uv закреплена в образе. Ruff в pre-commit, в терминале и в CI берётся
  из `uv.lock`. До этого в pre-commit была версия 0.11.4, а в проекте 0.17.5, и они
  проверяли код по-разному.
- **Команды**: в CI выполняются те же команды, что и локально.
- **Данные**: md5 данных, скачанных в CI, совпадает с `dvc.lock`.
- **Результат**: метрики `smoke-train` локально и в CI совпали полностью
  (`val_f1_macro = 0.622581555275924`).

Отличие одно: и там и там Python 3.13, но разные патч-версии (локально 3.13.5, в образе
3.13.13). На метрики это не повлияло.

## Локальный запуск

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest

export UV_ENV_FILE=.env        # MLFLOW_TRACKING_URI и MLFLOW_TRACKING_TOKEN
uv run dvc repro prepare
uv run python -m src.smoke_train
```
