import heapq

from collections import (
    Counter,
)
from math import sqrt
from movie_assistant.schemas import (
    KnnIndex,
)


def sort_movies_by_ratings_count(
        movies: dict[int, int]
) -> list[int]:

    return sorted(
        movies,
        key=lambda movie_id: (-movies[movie_id], movie_id),
    )


def generate_top_K_recommendations(
        sorted_movies_ids: list[int],
        rated_movie_ids: set[int],
        K: int
) -> list[int]:

    if K <= 0:
        raise ValueError("K должно быть положительным")

    recommendations: list[int] = []

    for movie_id in sorted_movies_ids:
        if movie_id not in rated_movie_ids:
            recommendations.append(movie_id)

            if len(recommendations) == K:
                break

    return recommendations


def find_movie_k_neighbors(
        movie_id: int,
        index: KnnIndex,
        rated_movie_ids: set[int],
        k: int
) -> list[tuple[int, float]]:

    user_ids = index["users_by_movie"].get(
        movie_id,
        set(),
    )

    movies_counts: Counter[int] = Counter()

    for user_id in user_ids:
        movies_counts.update(index["movies_by_user"][user_id])

    movie_users_count = len(user_ids)

    movie_similarities = (
        (
            candidate_id,
            (
                common_users_count
                / sqrt(
                    movie_users_count
                    * len(index["users_by_movie"][candidate_id])
                )
            ),
        )
        for candidate_id, common_users_count in movies_counts.items()
        if candidate_id != movie_id and candidate_id not in rated_movie_ids
    )

    movie_k_neighbors = heapq.nsmallest(
        k,
        movie_similarities,
        key=lambda x: (-x[-1], x[0]),
    )

    return movie_k_neighbors
