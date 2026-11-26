from dataclasses import dataclass

from movie_assistant.models import recommendations
from movie_assistant.evaluation.experiments import (
    prepare_recommendation_data,
    evaluate_recommendations,
)
from movie_assistant.models.recommendations import (
    sort_movies_by_ratings_count,
    generate_top_K_recommendations,
    build_knn_recommendations,
)
from movie_assistant.schemas import (
    GroupMetrics,
    KnnIndex,
    ModelResult,
    PeriodComparison,
    RecommendationExperiment,
)


SHORT_HISTORY_LIMIT = 5


@dataclass
class _GroupTotals:
    users_count: int = 0
    evaluated_users_count: int = 0
    total_hits_count: int = 0
    recall_sum: float = 0.0
    ndcg_sum: float = 0.0
    recommendations_count: int = 0
    personal_count: int = 0


def summarize_model(
        report: RecommendationExperiment,
        liked_counts_by_user: dict[int, int],
        personal_counts_by_user: dict[int, int],
        K: int
) -> ModelResult:

    if K <= 0:
        raise ValueError("K должно быть положительным")

    totals = {
        group: _GroupTotals()
        for group in ("all", "cold", "short", "long")
    }

    for user_id, user in report["users"].items():
        liked_count = liked_counts_by_user[user_id]
        personal_count = personal_counts_by_user[user_id]
        recommendations_count = len(user["recommendations"])

        if (
            not 0 <= personal_count <= recommendations_count <= K or
            liked_count < 0
        ):
            raise ValueError(f"Некорректные счётчики пользователя {user_id}")

        if not liked_count:
            group = "cold"
        elif liked_count <= SHORT_HISTORY_LIMIT:
            group = "short"
        else:
            group = "long"

        for total in (totals["all"], totals[group]):
            total.users_count += 1
            total.recommendations_count += recommendations_count
            total.personal_count += personal_count

            if user["targets_count"]:
                recall = user["recall"]
                ndcg = user["ndcg"]

                if recall is None or ndcg is None:
                    raise ValueError(
                        f"Не рассчитаны метрики пользователя {user_id}"
                    )

                total.evaluated_users_count += 1
                total.total_hits_count += user["hits_count"]
                total.recall_sum += recall
                total.ndcg_sum += ndcg

    groups: dict[str, GroupMetrics] = {}

    for group, total in totals.items():
        evaluated_users_count = total.evaluated_users_count
        slots_count = total.users_count * K

        groups[group] = {
            "users_count": total.users_count,
            "evaluated_users_count": evaluated_users_count,
            "total_hits_count": total.total_hits_count,

            "mean_recall": (
                total.recall_sum / evaluated_users_count
                if evaluated_users_count
                else None
            ),
            "mean_ndcg": (
                total.ndcg_sum / evaluated_users_count
                if evaluated_users_count
                else None
            ),

            "fill_rate": (
                total.recommendations_count / slots_count
                if slots_count
                else None
            ),
            "personal_rate": (
                total.personal_count / slots_count if slots_count else None
            ),
        }

    return {
        "report": report,
        "groups": groups,
    }


def compare_period(
        path: str,
        user_ids: set[int],
        k_values: tuple[int, ...],
        K: int,
        batch_size: int = 262_144,
        *,
        history_end: int,
        evaluation_end: int
) -> PeriodComparison:

    if (
        not k_values or
        min(k_values) <= 0 or
        len(set(k_values)) != len(k_values)
    ):
        raise ValueError("Нужны разные положительные значения k")

    if K <= 0 or batch_size <= 0:
        raise ValueError("K и размер порции должны быть положительными")

    if history_end >= evaluation_end:
        raise ValueError(
            "Конец истории должен быть раньше конца периода оценки"
        )

    if not user_ids:

        def empty_model() -> ModelResult:

            report = evaluate_recommendations(
                recommendations_by_user={},
                rated_movies_by_user={},
                validation_high_rated_movies_by_user={},
                movie_popularity={},
                K=K,
            )

            return summarize_model(
                report=report,
                liked_counts_by_user={},
                personal_counts_by_user={},
                K=K,
            )

        return {
            "popularity": empty_model(),
            "knn_by_k": {
                k: empty_model()
                for k in k_values
            },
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

    liked_counts_by_user = {
        user_id: len(index["movies_by_user"].get(user_id, set()))
        for user_id in user_ids
    }

    neighbors_by_user = recommendations.collect_neighbors_by_user(
        index,
        rated_movies_by_user,
        max(k_values),
    )

    def evaluate_model(
            recommendations_by_user: dict[int, list[int]],
            personal_counts_by_user: dict[int, int]
    ) -> ModelResult:

        report = evaluate_recommendations(
            recommendations_by_user=recommendations_by_user,
            rated_movies_by_user=rated_movies_by_user,
            validation_high_rated_movies_by_user=future_likes_by_user,
            movie_popularity=movie_popularity,
            K=K,
        )

        return summarize_model(
            report=report,
            liked_counts_by_user=liked_counts_by_user,
            personal_counts_by_user=personal_counts_by_user,
            K=K,
        )

    recommendations_by_user = {
        user_id: generate_top_K_recommendations(
            sorted_movies,
            rated_movies_by_user[user_id],
            K,
        )
        for user_id in user_ids
    }

    popularity = evaluate_model(
        recommendations_by_user=recommendations_by_user,
        personal_counts_by_user=dict.fromkeys(
            user_ids,
            0,
        ),
    )

    knn_by_k: dict[int, ModelResult] = {}

    for k in k_values:
        recommendations_by_user = {}
        personal_counts_by_user: dict[int, int] = {}

        for user_id in user_ids:
            candidate_scores = recommendations.score_neighbors(
                neighbors_by_user[user_id],
                k,
                include_contributions=False,
            )

            (
                recommendations_by_user[user_id],
                personal_counts_by_user[user_id],
            ) = build_knn_recommendations(
                candidate_scores,
                rated_movies_by_user[user_id],
                sorted_movies,
                K,
            )

        knn_by_k[k] = evaluate_model(
            recommendations_by_user=recommendations_by_user,
            personal_counts_by_user=personal_counts_by_user,
        )

    return {
        "popularity": popularity,
        "knn_by_k": knn_by_k,
    }


def select_best_k(
        knn_by_k: dict[int, ModelResult]
) -> int | None:

    best_k = None
    best_ndcg = None

    for k, model in knn_by_k.items():
        ndcg = model["report"]["mean_ndcg"]

        if ndcg is None:
            continue

        if (
            best_ndcg is None or
            ndcg > best_ndcg or
            (ndcg == best_ndcg and best_k is not None and k < best_k)
        ):
            best_k = k
            best_ndcg = ndcg

    return best_k
