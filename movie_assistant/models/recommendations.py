import heapq

from collections import (
    Counter,
    defaultdict,
)
from collections.abc import Iterable
from itertools import islice
from math import sqrt
from movie_assistant.schemas import (
    KnnIndex,
    CandidateScore,
    NeighborsByMovie,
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


def score_neighbors(
        neighbors_by_movie: NeighborsByMovie,
        k: int,
        *,
        include_contributions: bool = True
) -> dict[int, CandidateScore]:

    candidate_scores: dict[int, CandidateScore] = {}

    if k <= 0:
        raise ValueError("k должно быть положительным")

    for movie_id in sorted(neighbors_by_movie):
        for candidate_id, similarity in islice(
            neighbors_by_movie[movie_id],
            k,
        ):
            if candidate_id not in candidate_scores:
                candidate_scores[candidate_id] = {
                    "contributions": {},
                    "score": 0.0,
                }

            candidate_score = candidate_scores[candidate_id]

            if include_contributions:
                candidate_score["contributions"][movie_id] = similarity

            candidate_score["score"] += similarity

    return candidate_scores


def score_profile(
        high_rated_movie_ids: set[int],
        rated_movie_ids: set[int],
        index: KnnIndex,
        k: int
) -> dict[int, CandidateScore]:

    neighbors_by_movie: NeighborsByMovie = {}

    for movie_id in high_rated_movie_ids:
        movie_k_neighbors = find_movie_k_neighbors(
            movie_id,
            index,
            rated_movie_ids,
            k,
        )

        neighbors_by_movie[movie_id] = movie_k_neighbors

    score_profile = score_neighbors(
        neighbors_by_movie,
        k,
    )

    return score_profile


def group_requested_users_by_movie(
        index: KnnIndex,
        user_ids: Iterable[int]
) -> dict[int, set[int]]:

    requested_users_by_movie: dict[int, set[int]] = defaultdict(set)
    movies_by_user = index["movies_by_user"]

    for user_id in user_ids:
        for movie_id in movies_by_user.get(user_id, ()):
            requested_users_by_movie[movie_id].add(user_id)

    return requested_users_by_movie


def collect_neighbors_by_user(
        index: KnnIndex,
        rated_movies_by_user: dict[int, set[int]],
        max_k: int
) -> dict[int, NeighborsByMovie]:

    if max_k <= 0:
        raise ValueError("max_k должно быть положительным")

    neighbors_by_user: dict[int, NeighborsByMovie] = {
        user_id: {}
        for user_id in rated_movies_by_user
    }

    requested_users_by_movie = group_requested_users_by_movie(
        index,
        rated_movies_by_user.keys(),
    )

    for movie_id, user_ids in requested_users_by_movie.items():
        max_rated_count = max(
            len(rated_movies_by_user[user_id])
            for user_id in user_ids
        )

        movie_neighbors = find_movie_k_neighbors(
            movie_id,
            index,
            set(),
            max_k + max_rated_count,
        )

        for user_id in user_ids:
            rated_movie_ids = rated_movies_by_user[user_id]
            user_neighbors: list[tuple[int, float]] = []

            for neighbor in movie_neighbors:
                if neighbor[0] in rated_movie_ids:
                    continue

                user_neighbors.append(neighbor)

                if len(user_neighbors) == max_k:
                    break

            neighbors_by_user[user_id][movie_id] = user_neighbors

    return neighbors_by_user


def build_knn_recommendations(
        candidates: dict[int, CandidateScore],
        rated_movie_ids: set[int],
        sorted_movies_ids: list[int],
        K: int
) -> tuple[list[int], int]:

    knn_recommendations = heapq.nsmallest(
        K,
        candidates,
        key=lambda movie_id: (-candidates[movie_id]["score"], movie_id),
    )

    personal_recommendations_count = len(knn_recommendations)

    if personal_recommendations_count < K:
        excluded_movie_ids = rated_movie_ids.union(knn_recommendations)

        global_recommendations = generate_top_K_recommendations(
            sorted_movies_ids,
            excluded_movie_ids,
            K - personal_recommendations_count,
        )

        knn_recommendations += global_recommendations

    return (knn_recommendations, personal_recommendations_count)
