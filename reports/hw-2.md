# Отчёт по ДЗ-2: версионирование данных с DVC

## 1. Пайплайн

Этапы описаны в `dvc.yaml`:

| Этап | Команда | Вход | Выход |
|---|---|---|---|
| `get_data` | `uv run python -m src.get_data` | `src/get_data.py` | `data/raw` |
| `prepare` | `uv run python -m src.prepare` | `data/raw`, `src/prepare.py`, `src/utils.py`, параметры `prepare.*` из `params.yaml` | `data/processed` |

![uv run dvc dag](screenshots/dvc/dvc_dag.png )


## 2. DVC remote

Используется локальный remote: папка `dvc-storage` рядом с репозиторием. Секретов и токенов
в конфигурации нет.
![cat .dvc/config](screenshots/dvc/dvc_remote.png)

Путь задан относительно папки `.dvc/`.

## 3. Статус

```console
$ uv run dvc status
Data and pipelines are up to date.

$ uv run dvc status -c --all-tags
Cache and remote 'storage' are in sync.
```

Первая команда сравнивает рабочую копию с `dvc.lock`, вторая — кэш с remote для всех тегов.

## 4. Две версии данных


![Описание данных двух версий](screenshots/dvc/table_dvc_rev_diff.png)

Фильтрация применяется только к train: validation и test (по 1500 строк) в обеих версиях
одинаковые. `data/raw` между версиями не меняется.

## 5. Восстановление версий

Локальный кэш и данные удалены, после чего обе версии восстановлены из remote:

```bash
git checkout data-v1
uv run dvc checkout
rm -rf .dvc/cache data/raw data/processed
uv run dvc pull
wc -l data/processed/train.jsonl   # 10500
uv run dvc status                  # Data and pipelines are up to date.

git checkout data-v2
uv run dvc pull
wc -l data/processed/train.jsonl   # 10473
uv run dvc status                  # Data and pipelines are up to date.

git switch hw-2
```

Вывод терминала:

![Восстановление data-v1 и data-v2](screenshots/dvc/dvc_restore.png)

На скриншоте видно:

- сразу после `git checkout data-v1` DVC сообщает, что `data/processed` не соответствует
  `dvc.lock`, а `dvc checkout` это исправляет;
- после удаления кэша `dvc pull` получает из remote 8 файлов и восстанавливает `data/raw`
  и `data/processed`;
- при переходе на `data-v2` докачиваются только 2 файла: новый `train.jsonl` и описание папки.
