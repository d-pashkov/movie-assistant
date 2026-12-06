"""качество пятёрки, разнообразие жанров и редкость фильмов на дату выдачи"""

from itertools import combinations
from math import log2
from statistics import fmean
from typing import TypedDict

from movie_assistant.datasets.ranking import Window
from movie_assistant.schemas import RecommendationExperiment


class ListMetrics(TypedDict):
    precision: float | None
    hit_rate: float | None
    mrr: float | None
    diversity: float | None
    novelty_bits: float | None
    with_hits: int
    with_genre_pairs: int
    with_recommendations: int


def list_metrics(
        window: Window,
        report: RecommendationExperiment,
        genres: dict[int, set[str]]
) -> ListMetrics:
    """Для релевантности нужны цели. Свойства списка видны и без оценок."""

    catalog = window.catalog
    mass = int(catalog.popularity.sum()) + len(catalog.ids)

    with_hits = 0
    reciprocal_sum = 0.0
    diversities = []
    novelties = []

    for uid, row in report["users"].items():
        movies = row["recommendations"]

        if row["hits_count"]:
            with_hits += 1

            first = next(
                i
                for i, mid in enumerate(movies, 1)
                if mid in window.targets[uid]
            )

            reciprocal_sum += 1 / first

        if not movies:
            continue

        # Сглаживание даёт конечную редкость и для фильма без истории.
        novelties.append(
            fmean(
                log2(
                    mass
                    / (1 + int(catalog.popularity[catalog.positions[mid]]))
                )
                for mid in movies
            )
        )

        known = [
            genres[mid]
            for mid in movies
            if genres.get(mid)
        ]

        if len(known) >= 2:
            diversities.append(
                fmean(
                    1 - len(a & b) / len(a | b)
                    for a, b in combinations(
                        known,
                        2,
                    )
                )
            )

    count = report["evaluated_users_count"]

    return {
        "precision": report["total_hits_count"] / (5 * count)
        if count
        else None,
        "hit_rate": with_hits / count if count else None,
        "mrr": reciprocal_sum / count if count else None,
        "diversity": fmean(diversities) if diversities else None,
        "novelty_bits": fmean(novelties) if novelties else None,
        "with_hits": with_hits,
        "with_genre_pairs": len(diversities),
        "with_recommendations": len(novelties),
    }
