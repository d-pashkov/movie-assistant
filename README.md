# Movie Assistant

Персональные рекомендации на MovieLens 32M. Ищем похожие фильмы по пересечению аудиторий и дополняем короткие списки популярными фильмами.

## Установка

Из корня проекта выполните `uv sync --locked`. [uv](https://docs.astral.sh/uv/getting-started/installation/) установит Python 3.12 и зависимости.

## Примеры без MovieLens

```sh
uv run --locked python -m scripts.demo
uv run --locked python -m scripts.embeddings_demo scores
```

## Данные

Для расчётов на [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) выполните `uv run --locked python -m scripts.download_data`. Загрузчик проверит контрольные суммы и поместит три CSV в `data/`. Если архив уже скачан, добавьте `--archive /путь/к/ml-32m.zip`.

Для обновления локального каталога TMDB задайте переменную окружения `TMDB_TOKEN` и выполните `uv run --locked python -m movie_assistant.integrations.tmdb_catalog update`.

## Расчёты на MovieLens 32M

```sh
uv run --locked python main.py
uv run --locked python -m scripts.compare_smoothing
uv run --locked python -m scripts.rating_diagnostics
uv run --locked python -m scripts.compare_knn
uv run --locked python -m scripts.compare_short_history
uv run --locked python -m scripts.profile_knn --users 50
uv run --locked python -m scripts.validate_knn
uv run --locked python -m scripts.content_demo scores
uv run --locked python -m scripts.compare_hybrid
```

## Проверки

```sh
uv run --locked python -m unittest discover -s checks -p 'check_*.py'
```

Проверки работают без загрузки MovieLens.
