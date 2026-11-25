from collections import defaultdict
from collections.abc import Iterable
from math import fsum
from typing import cast

from movie_assistant.evaluation.rating_experiment import (
    prepare_rating_experiment,
)
from movie_assistant.evaluation.metrics import (
    report_rating_mse_by_movie_group,
    compute_recall_k,
    compute_hits_k,
    compute_ndcg_k,
)
from movie_assistant.schemas import (
    RatingExperiment,
    RecommendationData,
    RecommendationExperiment,
    UserRecommendationResult,
    KnnIndex,
    KnnDetails,
    KnnExperiment,
)
from movie_assistant.datasets.data import (
    read_ratings_batches,
    VALIDATION_START,
    TEST_START,
    RATING_THRESHOLD,
)
from movie_assistant.models.recommendations import (
    sort_movies_by_ratings_count,
    generate_top_K_recommendations,
    score_profile,
    build_knn_recommendations,
)


def run_rating_experiment(
        path: str,
        batch_size: int = 262_144
) -> RatingExperiment:

    prepared = prepare_rating_experiment(
        path,
        batch_size,
    )

    global_mean_rating = (
        fsum(
            stats["movie_ratings_sum"]
            for stats in prepared.train_stats.values()
        )
        / prepared.training["train_rating_count"]
    )

    mse_report = report_rating_mse_by_movie_group(
        prepared.test_stats,
        prepared.train_stats,
        global_mean_rating,
        include_all=True,
    )

    return {
        "training": prepared.training,
        "selection": prepared.selection,
        "brier": prepared.brier,
        "mse": mse_report,
    }


def _as_set_groups(
        groups: dict[int, set[int]]
) -> defaultdict[int, set[int]]:

    if isinstance(groups, defaultdict) and groups.default_factory is set:
        return groups

    return defaultdict(
        set,
        groups,
    )


def update_knn_index(
        index: KnnIndex,
        pairs: Iterable[tuple[int, int]]
) -> None:

    users_by_movie = _as_set_groups(index["users_by_movie"])
    movies_by_user = _as_set_groups(index["movies_by_user"])

    index["users_by_movie"] = users_by_movie
    index["movies_by_user"] = movies_by_user

    for user_id, movie_id in pairs:
        users_by_movie[movie_id].add(user_id)
        movies_by_user[user_id].add(movie_id)


def prepare_recommendation_data(
        path: str,
        user_ids: set[int],
        batch_size: int = 262_144,
        *,
        index: KnnIndex | None = None,
        history_end: int = VALIDATION_START,
        evaluation_end: int = TEST_START
) -> RecommendationData:

    if history_end >= evaluation_end:
        raise ValueError(
            "Конец истории должен быть раньше конца периода оценки"
        )

    if (
        index is not None and
        (index["users_by_movie"] or index["movies_by_user"])
    ):
        raise ValueError("Для нового периода нужен пустой индекс")

    movie_popularity: dict[int, int] = {}
    user_ids_list = list(user_ids)

    rated_movies_by_user: dict[int, set[int]] = {
        user_id: set()
        for user_id in user_ids
    }

    validation_high_rated_movies_by_user: dict[int, set[int]] = {
        user_id: set()
        for user_id in user_ids
    }

    for ratings_df in read_ratings_batches(
        path,
        batch_size,
        include_user_id=True,
    ):
        train_mask = ratings_df["timestamp"] < history_end

        validation_mask = (ratings_df["timestamp"] >= history_end) & (
            ratings_df["timestamp"] < evaluation_end
        )

        user_ids_mask = ratings_df["userId"].isin(user_ids_list)

        high_rating_mask = ratings_df["rating"] >= RATING_THRESHOLD

        if index is not None:
            high_rated_rows = ratings_df.loc[
                train_mask & high_rating_mask, ["userId", "movieId"]
            ]

            update_knn_index(
                index,
                high_rated_rows.itertuples(
                    index=False,
                    name=None,
                ),
            )

        batch_popularity = ratings_df.loc[train_mask, "movieId"].value_counts(
            sort=False
        )

        for key, count in batch_popularity.items():
            movie_id = cast(int, key)

            movie_popularity[movie_id] = (
                movie_popularity.get(movie_id, 0) + count
            )

        train_rows = ratings_df.loc[
            train_mask & user_ids_mask, ["userId", "movieId"]
        ]

        for user_id, movie_id in train_rows.itertuples(
            index=False,
            name=None,
        ):
            rated_movies_by_user[user_id].add(movie_id)

        validation_rows = ratings_df.loc[
            validation_mask & user_ids_mask & high_rating_mask,
            ["userId", "movieId"],
        ]

        for user_id, movie_id in validation_rows.itertuples(
            index=False,
            name=None,
        ):
            validation_high_rated_movies_by_user[user_id].add(movie_id)

    return RecommendationData(
        movie_popularity,
        rated_movies_by_user,
        validation_high_rated_movies_by_user,
    )


def evaluate_recommendations(
        recommendations_by_user: dict[int, list[int]],
        rated_movies_by_user: dict[int, set[int]],
        validation_high_rated_movies_by_user: dict[int, set[int]],
        movie_popularity: dict[int, int],
        K: int
) -> RecommendationExperiment:

    if K <= 0:
        raise ValueError("K должно быть положительным")

    users: dict[int, UserRecommendationResult] = {}

    evaluated_users_count = 0
    total_targets_before_filtering = 0
    total_targets_count = 0
    total_hits_count = 0

    recall_sum = 0.0
    ndcg_sum = 0.0

    for user_id, recommendations in recommendations_by_user.items():
        rated_movie_ids = rated_movies_by_user[user_id]

        validation_high_rated_movie_ids = validation_high_rated_movies_by_user[
            user_id
        ]

        if (
            len(recommendations) > K or
            len(set(recommendations)) != len(recommendations)
        ):
            raise ValueError(
                f"В выдаче пользователя {user_id} больше K мест или есть повторы"
            )

        if any(
            movie_id in rated_movie_ids or movie_id not in movie_popularity
            for movie_id in recommendations
        ):
            raise ValueError(
                f"В выдаче пользователя {user_id} есть недоступный фильм"
            )

        targets = validation_high_rated_movie_ids - rated_movie_ids
        targets_before_filtering = len(targets)

        targets = targets & movie_popularity.keys()

        if targets:
            evaluated_users_count += 1

        hits_count = compute_hits_k(
            recommendations,
            targets,
        )

        recall = compute_recall_k(
            hits_count,
            len(targets),
        )

        ndcg = compute_ndcg_k(
            recommendations,
            targets,
            K,
        )

        total_hits_count += hits_count
        total_targets_before_filtering += targets_before_filtering
        total_targets_count += len(targets)

        recall_sum += recall or 0.0
        ndcg_sum += ndcg or 0.0

        users[user_id] = {
            "recommendations": recommendations,
            "targets_count": len(targets),
            "hits_count": hits_count,
            "recall": recall,
            "ndcg": ndcg,
        }

    mean_recall = (
        recall_sum / evaluated_users_count if evaluated_users_count else None
    )

    mean_ndcg = (
        ndcg_sum / evaluated_users_count if evaluated_users_count else None
    )

    return {
        "users": users,
        "evaluated_users_count": evaluated_users_count,
        "total_targets_before_filtering": total_targets_before_filtering,
        "total_targets_count": total_targets_count,
        "total_hits_count": total_hits_count,
        "mean_recall": mean_recall,
        "mean_ndcg": mean_ndcg,
    }


def run_recommendation_experiment(
        path: str,
        user_ids: set[int],
        K: int,
        batch_size: int = 262_144
) -> RecommendationExperiment:

    if K <= 0:
        raise ValueError("K должно быть положительным")

    (
        movie_popularity,
        rated_movies_by_user,
        future_likes_by_user,
    ) = prepare_recommendation_data(
        path,
        user_ids,
        batch_size,
    )

    sorted_movies = sort_movies_by_ratings_count(movie_popularity)

    recommendations_by_user = {
        user_id: generate_top_K_recommendations(
            sorted_movies,
            rated_movies_by_user[user_id],
            K,
        )
        for user_id in user_ids
    }

    return evaluate_recommendations(
        recommendations_by_user=recommendations_by_user,
        rated_movies_by_user=rated_movies_by_user,
        validation_high_rated_movies_by_user=future_likes_by_user,
        movie_popularity=movie_popularity,
        K=K,
    )


def run_knn_experiment(
        path: str,
        user_ids: set[int],
        k: int,
        K: int,
        batch_size: int = 262_144,
        *,
        history_end: int = VALIDATION_START,
        evaluation_end: int = TEST_START
) -> KnnExperiment:

    if k <= 0 or K <= 0:
        raise ValueError("k и K должны быть положительными")

    if not user_ids:
        return {
            "report": evaluate_recommendations(
                recommendations_by_user={},
                rated_movies_by_user={},
                validation_high_rated_movies_by_user={},
                movie_popularity={},
                K=K,
            ),
            "details": {},
        }

    index: KnnIndex = {
        "users_by_movie": {},
        "movies_by_user": {},
    }

    (
        movie_popularity,
        rated_movies_by_user,
        future_likes_by_user,
    ) = prepare_recommendation_data(
        path,
        user_ids,
        batch_size,
        index=index,
        history_end=history_end,
        evaluation_end=evaluation_end,
    )

    sorted_movies = sort_movies_by_ratings_count(movie_popularity)

    recommendations_by_user: dict[int, list[int]] = {}
    details: dict[int, KnnDetails] = {}

    for user_id in user_ids:
        rated_movie_ids = rated_movies_by_user[user_id]
        high_rated_movie_ids = index["movies_by_user"].get(user_id, set())

        candidate_scores = score_profile(
            high_rated_movie_ids,
            rated_movie_ids,
            index,
            k,
        )

        recommendations, personal_recommendations_count = (
            build_knn_recommendations(
                candidate_scores,
                rated_movie_ids,
                sorted_movies,
                K,
            )
        )

        recommendations_by_user[user_id] = recommendations

        details[user_id] = {
            "rated_count": len(rated_movie_ids),
            "liked_count": len(high_rated_movie_ids),
            "candidates_count": len(candidate_scores),
            "personal_count": personal_recommendations_count,
            "leaders": {
                movie_id: candidate_scores[movie_id]
                for movie_id in recommendations[
                    :personal_recommendations_count
                ]
            },
        }

    report = evaluate_recommendations(
        recommendations_by_user=recommendations_by_user,
        rated_movies_by_user=rated_movies_by_user,
        validation_high_rated_movies_by_user=future_likes_by_user,
        movie_popularity=movie_popularity,
        K=K,
    )

    return {
        "report": report,
        "details": details,
    }
