# Movie Assistant

Приложение подбирает фильмы для одного зрителя или компании до 8 человек. Учитывает любимые фильмы, жанры и годы выпуска. Возвращает до 5 рекомендаций с пояснениями в формате JSON.

[Схема проекта](ARCHITECTURE.md) · [Анализ MovieLens](notebooks/movielens_eda.ipynb) · [Сравнение kNN и популярности](notebooks/knn_comparison.ipynb) · [Подбор параметров](notebooks/ml_experiments.ipynb) · [Код по темам](SKILLS.md)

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

## Результаты на MovieLens 32M

Из шести источников собираем кандидатов и выбираем топ-5. Учитываем доступные на начало года фильмы, которые зритель ещё не оценивал. Попадание засчитываем, если за год он поставил фильму хотя бы 4 балла. Обучение — 2018 год, валидация — 2019. В каждом тестовом году по 600 активных пользователей. NDCG@5 усредняем по зрителям с целями. Чем выше попадание, тем больше его вклад.

| Год | Пользователей с целями | Гибрид | ALS | CatBoostClassifier | CatBoostRanker |
|---|---:|---:|---:|---:|---:|
| 2020 | 392 | 0,11831 | 0,12610 | **0,17853** | 0,16414 |
| 2021 | 375 | 0,10408 | 0,09227 | 0,11738 | **0,11931** |
| 2022 | 395 | 0,08005 | 0,07175 | 0,10119 | **0,10522** |

Больше всего целей теряется при отборе кандидатов. В 2022 году из 6 854 целевых пар до ранжировщика дошли 1 318, в топ-5 попали 188. По фильмам без прошлых оценок за три года отбор прошли 3 цели из 438. В топ-5 не попала ни одна.

[Условия экспериментов, команды и замеры](EXPERIMENTS.md) · [Ранжирование](results/ranking/summary.json) · [QuerySoftMax и PyTorch](EXPERIMENTS.md#сравнение-на-одних-кандидатах) · [Ошибки прогноза](results/comparison/ratings.json)

## Проверки

```sh
uv run --locked python -m scripts.demo
uv run --locked python -m unittest discover -s checks -p 'check_*.py'
```

Демо и тесты работают без MovieLens. Для всех тестов добавьте `--all-extras` после `uv run`. Для запуска ноутбуков нужны `uv sync --locked --extra notebook` и ядро из `.venv`. Графики уже сохранены.
