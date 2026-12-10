# Как работает Movie Assistant

Командная строка и [HTTP API](api.py) используют один подбор по профилям зрителей. [Сравнение моделей](EXPERIMENTS.md#сравнение-на-одних-кандидатах) запускается отдельно на MovieLens.

```mermaid
flowchart TD
    demo["Учебный каталог"] --> library
    tmdb["Снимок TMDB"] --> library
    lens["MovieLens 32M"] --> library
    lens --> offline["Офлайн-эксперименты"]
    library["Подготовка каталога"] -->|"Карточки и признаки"| pick
    people["Профили зрителей"] -->|"Вкусы и ограничения"| pick
    pick["Подбор в приложении"] --> cards(["До 5 фильмов с пояснениями"])
    offline --> reports(["Отчёты и модели"])
    classDef source fill:#E5EFFD,stroke:#618BC3,color:#15345E
    classDef result fill:#DCF5E9,stroke:#369476,color:#123F34
    class demo,tmdb,lens,people source
    class cards,reports result
```

## Как выбираются фильмы

Для каждого фильма считаем средний или минимальный балл по группе с учётом ограничений каждого участника.

```mermaid
flowchart TD
    request["Профили зрителей"] --> liked["Любимые фильмы"]
    request --> limits["Исключения, жанры и годы"]
    liked --> profile["Сходство по содержанию"]
    liked -.-> other["Аудитория или эмбеддинги"]
    profile --> blend["Личный балл"]
    other --> blend
    blend --> group["Среднее или минимум"]
    liked -->|"Уже видели"| blocked
    limits --> blocked["Общие запреты"]
    group -->|"Баллы фильмов"| top["Отбор лучших фильмов"]
    blocked -->|"Исключить из отбора"| top
    top --> answer(["Карточки с пояснениями"])
    style request fill:#E5EFFD,stroke:#618BC3,color:#15345E
    style blocked fill:#FFF0D6,stroke:#C88A2C,color:#67420B
    style answer fill:#DCF5E9,stroke:#369476,color:#123F34
```

## Как проверяем качество

Попадание засчитываем, если зритель поставил рекомендованному фильму хотя бы 4 балла за период проверки.

```mermaid
flowchart TD
    ratings["Оценки MovieLens"] -->|"До даты выдачи"| past["История зрителей"]
    movies["Каталог на дату"] --> rank["Сравниваемые модели"]
    past --> rank
    rank --> lists["Топ-5 для каждого зрителя"]
    ratings -->|"С даты выдачи"| future["Новые оценки ≥ 4"]
    lists --> check["Сверка с целями"]
    future --> check
    check --> metrics(["Recall@5 и NDCG@5"])
    classDef source fill:#E5EFFD,stroke:#618BC3,color:#15345E
    class ratings,movies source
    style metrics fill:#DCF5E9,stroke:#369476,color:#123F34
```

## Двухэтапное ранжирование

Классификатор, парный и списочный ранжировщики CatBoost и опциональная сеть PyTorch выбирают до пяти фильмов из одного списка кандидатов без повторов.

```mermaid
flowchart TD
    history["История до начала года"] --> retrieval["Шесть способов отбора"]
    retrieval -->|"До 40 от каждого"| pool["Кандидаты без повторов"]
    pool --> features["11 признаков для каждой пары"]
    features --> score["Повторное ранжирование"]
    score --> topFive(["Топ-5 для зрителя"])
    pool -->|"Все кандидаты"| test["Проверка обоих этапов"]
    topFive -->|"Итоговый список"| test
    goals["Высокие оценки за год"] -->|"Цели"| test
    classDef source fill:#E5EFFD,stroke:#618BC3,color:#15345E
    class history,goals source
    style test fill:#DCF5E9,stroke:#369476,color:#123F34
```
