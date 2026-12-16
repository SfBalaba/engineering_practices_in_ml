# Отчёт по ДЗ-6: сайт проекта на Quarto

**Сайт:** <https://engineering-practices-in-ml-c96250.gitlab.io>

| Что | Ссылка |
|---|---|
| Репозиторий, ветка `hw-6` | [GitLab](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/tree/hw-6) |
| Pipeline, который собрал и опубликовал сайт | [#3210321040](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/pipelines/3210321040) |
| Job публикации | [pages #19059073649](https://gitlab.com/sf_balaba/engineering_practices_in_ml/-/jobs/19059073649) |

## Сборка

```bash
git clone -b hw-6 https://gitlab.com/sf_balaba/engineering_practices_in_ml.git
cd engineering_practices_in_ml
uv run --group docs quarto render docs
```

Отдельно устанавливать Quarto не нужно: он указан в группе зависимостей `docs`, его версия
(1.11.9) закреплена в `uv.lock`. Если Quarto уже доступен в активном окружении проекта, команда
сокращается до `quarto render docs`. Сайт появляется в `docs/_site/`:

```text
Output created: _site/index.html
```

После сборки [src/check_site.py](../src/check_site.py) проверяет внутренние ссылки, якоря и
изображения:

```text
$ uv run python -m src.check_site
Проверено внутренних ссылок и файлов: 117, все работают
```

## Страницы

| Страница | Исходник | Содержание |
|---|---|---|
| [Задача и данные](https://engineering-practices-in-ml-c96250.gitlab.io/) | [docs/index.qmd](../docs/index.qmd) | что делает модель, примеры, датасет, подготовка, ограничения |
| [Установка и запуск](https://engineering-practices-in-ml-c96250.gitlab.io/setup.html) | [docs/setup.qmd](../docs/setup.qmd) | путь от пустой системы до ответа модели, частые проблемы |
| [Результаты](https://engineering-practices-in-ml-c96250.gitlab.io/results.html) | [docs/results.qmd](../docs/results.qmd) | таблица из ДЗ-3, два графика, выводы |

Все страницы доступны из верхнего меню.

![Главная страница](screenshots/quarto/01_index.png)

![Установка и запуск](screenshots/quarto/02_setup.png)

## Результаты экспериментов на сайте

`mlflow.db` не хранится в Git, поэтому [src/export_results.py](../src/export_results.py) выгружает
запуски ДЗ-3 в [docs/data/experiments.csv](../docs/data/experiments.csv). Таблица, графики и числа
в главном выводе строятся из этого файла при сборке, поэтому не расходятся между собой.

Выгрузка останавливается с ошибкой, если нет одного из вариантов, запуски сделаны на разных
коммитах или версия данных в них отличается от `dvc.lock`. Значения совпадают с
[отчётом по ДЗ-3](hw-3.md).

Если провести новые эксперименты и не повторить выгрузку, сайт покажет прежние числа. Команда
обновления и коммит запусков указаны внизу страницы результатов.

![Страница результатов](screenshots/quarto/03_results.png)

## Проверка в чистом окружении

**Сборка.** Job `pages` в [.gitlab-ci.yml](../.gitlab-ci.yml) после каждого push в `hw-6` собирает
сайт в новом контейнере, проверяет ссылки и публикует результат на GitLab Pages. Он запускается
только после успеха `lint` и `test`. Если сборка или проверка ссылок падает, опубликованным
остаётся прежний сайт.

**Инструкция.** Команды со страницы «Установка и запуск» выполнены в пустом контейнере
`debian:trixie-slim`, где были только Git и `curl`, без Python и uv:

| Шаг | Результат |
|---|---|
| Установка uv, клонирование, `uv sync --locked` | Python и библиотеки установлены |
| `uv run dvc repro` | модель совпала с исходной: `dvc.lock` и `metrics.json` не изменились |
| Пример предсказания | `позитивный`, как указано на странице |
| `uv run python -m src.experiments` | выбран `char-ngrams`, как в ДЗ-3 |
| Изменение `C` и `uv run dvc repro` | повторились только `train` и `evaluate` |
| `quarto render docs` | сайт собран |

Путь до первого ответа модели занял около двух минут.

Проверка нашла ошибку в инструкции: на странице было обещано, что `dvc repro` напечатает метрики.
У нового пользователя этого не происходит: модель получается такой же, и DVC пропускает
`evaluate`. Теперь метрики показывает `uv run dvc metrics show`, а сообщение DVC объяснено.

**Опубликованный сайт** открывается без входа в GitLab. Проверены переходы по меню, загрузка
изображений, внутренние и внешние ссылки.
