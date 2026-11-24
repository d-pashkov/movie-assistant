from math import (
    fsum,
    log2,
)
from typing import Optional

from movie_assistant.datasets.data import RATING_THRESHOLD
from movie_assistant.datasets.rating_stats import (
    RatingsBase,
    get_rating_stats,
)
from movie_assistant.schemas import (
    MovieRatings,
    StatsByMovie,
    RatingMseReportRow,
)


def compute_global_mean_rating(
        ratings_base: list[MovieRatings]
) -> float:

    if not ratings_base:
        raise ValueError("Для средней нужна хотя бы одна обучающая оценка")

    return fsum(
        rating["rating"]
        for rating in ratings_base
    ) / len(
        ratings_base
    )


def compute_global_rating_mse(
        test_ratings_base: list[MovieRatings],
        global_mean_rating: float
) -> Optional[float]:

    if not test_ratings_base:
        return None

    squared_diffs = fsum(
        (rating["rating"] - global_mean_rating) ** 2
        for rating in test_ratings_base
    )

    return squared_diffs / len(test_ratings_base)


def compute_local_ratings_mse(
        test_ratings_base: list[MovieRatings],
        stats_by_movies: dict[int, StatsByMovie],
        global_mean_rating: float
) -> Optional[float]:

    if not test_ratings_base:
        return None

    squared_diffs = 0.0

    for rating in test_ratings_base:
        movie_stats = stats_by_movies.get(rating["movie_id"])

        prediction = (
            movie_stats["movie_ratings_mean"]
            if movie_stats
            else global_mean_rating
        )

        squared_diffs += (rating["rating"] - prediction) ** 2

    return squared_diffs / len(test_ratings_base)


def calc_group_error(
        squared_diffs: dict[str, float],
        group: str,
        rating_count: int
) -> Optional[float]:

    if not rating_count:
        return None

    total = (
        fsum(squared_diffs.values())
        if group == "all"
        else squared_diffs[group]
    )

    return total / rating_count


def report_rating_mse_by_movie_group(
        test_ratings_base: RatingsBase,
        stats_by_movies: dict[int, StatsByMovie],
        global_mean_rating: float,
        *,
        include_all: bool = False
) -> list[RatingMseReportRow]:

    test_stats = get_rating_stats(test_ratings_base)

    rating_counts = {
        "known": 0,
        "new": 0,
    }

    global_errors = {
        "known": 0.0,
        "new": 0.0,
    }

    local_errors = {
        "known": 0.0,
        "new": 0.0,
    }

    for movie_id, stats in test_stats.items():
        movie_stats = stats_by_movies.get(movie_id)
        group = "known" if movie_stats else "new"
        rating_counts[group] += stats["movie_ratings_count"]

        global_error = calc_rating_error_sum(
            stats,
            global_mean_rating,
        )

        global_errors[group] += global_error

        if movie_stats:
            local_errors[group] += calc_rating_error_sum(
                stats,
                movie_stats["movie_ratings_mean"],
            )
        else:
            local_errors[group] += global_error

    report: list[RatingMseReportRow] = []
    groups = ("all", "known", "new") if include_all else ("known", "new")

    for group in groups:
        count = (
            sum(rating_counts.values())
            if group == "all"
            else rating_counts[group]
        )

        report.append(
            {
                "group": group,
                "rating_count": count,
                "global_mse": calc_group_error(
                    global_errors,
                    group,
                    count,
                ),
                "local_mse": calc_group_error(
                    local_errors,
                    group,
                    count,
                ),
            }
        )

    return report


def calc_brier_error_sum(
        movie_stats: StatsByMovie,
        predicted_probability: float
) -> float:

    high_count = movie_stats["movie_high_ratings_count"]
    low_count = movie_stats["movie_ratings_count"] - high_count

    return (
        high_count * (1 - predicted_probability) ** 2
        + low_count * predicted_probability**2
    )


def calc_rating_error_sum(
        movie_stats: StatsByMovie,
        predicted_rating: float
) -> float:

    squared_diffs = (
        movie_stats["movie_squared_ratings_sum"]
        - 2 * predicted_rating * movie_stats["movie_ratings_sum"]
        + movie_stats["movie_ratings_count"] * predicted_rating**2
    )

    return max(0.0, squared_diffs)


def compute_brier_score(
        test_ratings_base: RatingsBase,
        predicted_probability: float,
        rating_threshold: float = RATING_THRESHOLD,
        *,
        movie_probabilities: Optional[dict[int, float]] = None
) -> Optional[float]:

    if not test_ratings_base:
        return None

    probabilities = movie_probabilities or {}

    if isinstance(test_ratings_base, dict):
        ratings_count = 0
        squared_diffs = 0.0

        for movie_id, movie_stats in test_ratings_base.items():
            probability = probabilities.get(
                movie_id,
                predicted_probability,
            )

            ratings = movie_stats.get("movie_ratings_arr")

            if isinstance(ratings, list):
                for rating in ratings:
                    squared_diffs += (
                        probability - int(rating >= rating_threshold)
                    ) ** 2

                    ratings_count += 1
            else:
                if (
                    movie_stats.get(
                        "rating_threshold",
                        RATING_THRESHOLD,
                    )
                    != rating_threshold
                ):
                    raise ValueError(
                        "Для другого порога нужно пересчитать статистику по оценкам"
                    )

                squared_diffs += calc_brier_error_sum(
                    movie_stats,
                    probability,
                )

                ratings_count += movie_stats["movie_ratings_count"]

        return squared_diffs / ratings_count if ratings_count else None

    squared_diffs = 0.0

    for row in test_ratings_base:
        probability = probabilities.get(
            row["movie_id"],
            predicted_probability,
        )

        squared_diffs += (
            probability - int(row["rating"] >= rating_threshold)
        ) ** 2

    return squared_diffs / len(test_ratings_base)


def compute_recall_k(
        hits_count: int,
        targets_count: int
) -> Optional[float]:

    return hits_count / targets_count if targets_count != 0.0 else None


def compute_hits_k(
        recommendations: list[int],
        targets: set[int]
) -> int:

    hit_counter = 0

    for rec in recommendations:
        if rec in targets:
            hit_counter += 1

    return hit_counter


def compute_dcg_k(
        recommendations: list[int],
        targets: set[int]
) -> float:

    DCG = 0.0

    for i, rec in enumerate(recommendations):
        if rec in targets:
            DCG += 1 / log2(i + 2)

    return DCG


def compute_ndcg_k(
        recommendations: list[int],
        targets: set[int],
        K: int
) -> Optional[float]:

    if K <= 0 or len(recommendations) > K:
        raise ValueError("Для NDCG нужна выдача длиной до положительного K")

    if not targets:
        return None

    min_len = min(len(targets), K)

    idcg = 0.0

    for i in range(min_len):
        idcg += 1 / log2(i + 2)

    return (
        compute_dcg_k(
            recommendations,
            targets,
        )
        / idcg
    )
