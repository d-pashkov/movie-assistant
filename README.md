# Movie Assistant

Проект по подбору фильмов на данных MovieLens 32M.

## Установка

Из корня проекта выполните `uv sync --locked`. [uv](https://docs.astral.sh/uv/getting-started/installation/) установит Python 3.12 и зависимости.

## Проверки

```sh
uv run --locked python -m unittest discover -s checks -p 'check_*.py'
```

Проверки работают без загрузки MovieLens.
