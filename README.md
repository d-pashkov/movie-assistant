# Movie Assistant

Приложение подбирает фильмы для одного зрителя или компании до 8 человек. Учитывает любимые фильмы, жанры и годы выпуска. Возвращает до 5 рекомендаций с пояснениями в формате JSON.

## Запуск

Для запуска на [учебном каталоге](examples/films.csv) выполните `uv sync --locked` из корня проекта. [uv](https://docs.astral.sh/uv/getting-started/installation/) установит Python 3.12 и зависимости.

```sh
uv run --locked python app.py --search Джуманджи
uv run --locked python app.py --member '{"liked":[862,8844]}'
uv run --locked python app.py --member '{"liked":[8844]}' --member '{"liked":[603]}' --rule maximin
```

Поиск вернёт ID «Джуманджи» (`8844`). В `liked` передайте ID понравившихся фильмов. Для каждого зрителя укажите отдельный `--member`. В последнем примере по минимальному баллу (`maximin`) лидирует «Суперсемейка», по среднему (`mean`, по умолчанию) выигрывает «Начало».

**HTTP API** запускается командой `uv run --locked --extra api uvicorn api:app`. Откройте [поиск и подбор в браузере](http://127.0.0.1:8000/docs). Для MovieLens добавьте перед командой `MOVIE_ASSISTANT_DATA=data`.

**Docker** позволяет запустить `app.py` с теми же аргументами без установки uv. Соберите образ из корня проекта. Последняя команда подключает `data/` только для чтения и загружает весь MovieLens 32M (`movies.csv` и `ratings.csv`) даже для поиска.

```sh
docker build -t movie-assistant .
docker run --rm movie-assistant --search Джуманджи
docker run --rm -v "$PWD/data:/app/data:ro" movie-assistant --movielens --search "Toy Story"
```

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
uv run --locked python -m scripts.sql_report
uv run --locked python -m scripts.movie_eda
uv run --locked python -m scripts.ranking_experiment
uv run --locked python -m scripts.recommend_ranker --user-id 1280 --year 2022
uv run --locked python -m scripts.profile_ranking --profiles 60 --year 2022
uv run --locked python -m scripts.ml_experiments
uv run --locked python -m scripts.compare_rankers
uv run --locked --extra neural python -m scripts.compare_rankers --neural
```

Команда `scripts.ranking_experiment` обучает модели и перезаписывает отчёт и веса ранжировщика в `results/ranking/`.

## Эксперименты

[Анализ MovieLens](notebooks/movielens_eda.ipynb) · [Сравнение kNN и популярности](notebooks/knn_comparison.ipynb) · [Подбор параметров](notebooks/ml_experiments.ipynb)

Для запуска ноутбуков выполните `uv sync --locked --extra notebook` и выберите ядро из `.venv`.

## Проверки

```sh
uv run --locked python -m unittest discover -s checks -p 'check_*.py'
```

Проверки работают без загрузки MovieLens. Для запуска всех проверок добавьте `--all-extras` после `uv run`.
