# Movie Assistant

Проект по подбору фильмов на данных MovieLens 32M.

## Установка

Из корня проекта выполните `uv sync --locked`. [uv](https://docs.astral.sh/uv/getting-started/installation/) установит Python 3.12 и зависимости.

## Данные

Для расчётов на [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) выполните `uv run --locked python -m scripts.download_data`. Загрузчик проверит контрольные суммы и поместит три CSV в `data/`. Если архив уже скачан, добавьте `--archive /путь/к/ml-32m.zip`.

## Проверки

```sh
uv run --locked python -m unittest discover -s checks -p 'check_*.py'
```

Проверки работают без загрузки MovieLens.
