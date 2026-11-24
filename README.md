# Movie Assistant

Проект по подбору фильмов на MovieLens 32M. Базовая модель предлагает популярные фильмы, которые зритель ещё не оценивал. Качество списка измеряем по будущим высоким оценкам.

## Установка

Из корня проекта выполните `uv sync --locked`. [uv](https://docs.astral.sh/uv/getting-started/installation/) установит Python 3.12 и зависимости.

## Данные

Для расчётов на [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) выполните `uv run --locked python -m scripts.download_data`. Загрузчик проверит контрольные суммы и поместит три CSV в `data/`. Если архив уже скачан, добавьте `--archive /путь/к/ml-32m.zip`.

## Расчёты на MovieLens 32M

```sh
uv run --locked python main.py
uv run --locked python -m scripts.compare_smoothing
uv run --locked python -m scripts.rating_diagnostics
```

## Проверки

```sh
uv run --locked python -m unittest discover -s checks -p 'check_*.py'
```

Проверки работают без загрузки MovieLens.
