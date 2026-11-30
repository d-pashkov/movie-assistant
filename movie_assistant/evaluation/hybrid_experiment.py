"""сравнение моделей на одном каталоге и одной истории MovieLens"""

import numpy as np

from movie_assistant.datasets.snapshot import Snapshot
from movie_assistant.evaluation.experiments import evaluate_recommendations
from movie_assistant.models.hybrid import (
    blend,
    similarities,
)
from movie_assistant.schemas import RecommendationExperiment


def compare_models(
        data: Snapshot,
        weights: tuple[float, ...],
        limit: int = 5
) -> dict[str, dict[str, RecommendationExperiment]]:

    catalog = data.catalog

    methods = {
        "audience": 0.0,
        "genres": 1.0,
    }

    for weight in weights:
        if not 0 < weight < 1:
            raise ValueError("Для гибрида нужен внутренний вес")

        methods[f"hybrid_{weight}"] = weight

    rankings: dict[str, dict[int, list[int]]] = {
        name: {}
        for name in ["popularity", *methods]
    }

    empty = np.full(
        len(catalog.ids),
        np.nan,
    )

    for user, rated in data.rated.items():
        liked = sorted(
            catalog.positions[key]
            for key in data.liked.get(user, set())
        )

        rankings["popularity"][user] = catalog.top(
            empty,
            rated,
            limit,
        )

        content = similarities(
            data.content,
            liked,
        )

        audience = similarities(
            data.audience,
            liked,
        )

        for name, weight in methods.items():
            rankings[name][user] = catalog.top(
                blend(
                    content,
                    audience,
                    weight,
                ),
                rated,
                limit,
            )

    counts = dict(
        zip(
            catalog.ids,
            catalog.popularity.tolist(),
        )
    )

    goals = {
        user: data.future.get(user, set())
        for user in data.rated
    }

    cold = {
        user: {
            key
            for key in targets
            if counts.get(key) == 0
        }
        for user, targets in goals.items()
    }

    # для фильмов без оценок сохраняем их места в общей выдаче
    return {
        group: {
            name: evaluate_recommendations(
                recommendations_by_user=lists,
                rated_movies_by_user=data.rated,
                validation_high_rated_movies_by_user=targets,
                movie_popularity=counts,
                K=limit,
            )
            for name, lists in rankings.items()
        }
        for group, targets in (("all", goals), ("cold", cold))
    }
