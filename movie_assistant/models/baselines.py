from math import (
    fsum,
    isfinite,
)
from typing import (
    Optional,
    Union,
)

from movie_assistant.datasets.data import RATING_THRESHOLD
from movie_assistant.evaluation.metrics import (
    calc_brier_error_sum,
    calc_group_error,
)
from movie_assistant.datasets.rating_stats import (
    RatingsBase,
    get_rating_stats,
)
from movie_assistant.schemas import (
    MovieCounts,
    RatingCounts,
    StatsByMovie,
    RatingBrierReportRow,
)


SMOOTHING_WEIGHTS = (0, 5, 20, 100)


def train(
        ratings: RatingsBase
) -> tuple[dict[int, RatingCounts], float]:

    counts: dict[int, RatingCounts] = {}
    total_high = 0
    ratings_count = 0

    if isinstance(ratings, dict):
        for movie_id, stats in ratings.items():
            high = stats["movie_high_ratings_count"]
            total = stats["movie_ratings_count"]

            if total:
                counts[movie_id] = RatingCounts(
                    high,
                    total,
                )

                total_high += high
                ratings_count += total
    else:
        for row in ratings:
            movie_id = row["movie_id"]
            is_high = int(row["rating"] >= RATING_THRESHOLD)
            high, total = counts.get(movie_id, (0, 0))

            counts[movie_id] = RatingCounts(
                high + is_high,
                total + 1,
            )

            total_high += is_high

        ratings_count = len(ratings)

    if not ratings_count:
        raise ValueError("Для train нужны оценки")

    return counts, total_high / ratings_count


def compute_smoothed_high_rating_probability(
        stats_by_movies: Union[MovieCounts, dict[int, StatsByMovie]],
        movie_id: int,
        global_high_rating_probability: float,
        smoothing_factor: float = 5.0
) -> float:

    if not isfinite(smoothing_factor) or smoothing_factor < 0:
        raise ValueError(
            "Вес сглаживания должен быть конечным и неотрицательным"
        )

    if not 0 <= global_high_rating_probability <= 1:
        raise ValueError("Вероятность должна быть от 0 до 1")

    movie_stats = stats_by_movies.get(movie_id)

    if movie_stats is None:
        return global_high_rating_probability

    if isinstance(movie_stats, dict):
        high = movie_stats["movie_high_ratings_count"]
        total = movie_stats["movie_ratings_count"]
    else:
        high, total = movie_stats

    if not total:
        return global_high_rating_probability

    return (high + smoothing_factor * global_high_rating_probability) / (
        total + smoothing_factor
    )


def validate(
        ratings: RatingsBase,
        counts: MovieCounts,
        global_p: float,
        weights: tuple[float, ...] = SMOOTHING_WEIGHTS
) -> tuple[float, dict[float, float]]:

    if not ratings or not weights:
        raise ValueError("Для validation нужны оценки и веса")

    validation_stats = get_rating_stats(ratings)

    ratings_count = sum(
        stats["movie_ratings_count"]
        for stats in validation_stats.values()
    )

    if not ratings_count:
        raise ValueError("Для validation нужны оценки")

    brier_by_m: dict[float, float] = {}

    for m in weights:
        squared_diffs = fsum(
            calc_brier_error_sum(
                stats,
                compute_smoothed_high_rating_probability(
                    counts,
                    movie_id,
                    global_p,
                    m,
                ),
            )
            for movie_id, stats in validation_stats.items()
        )

        brier_by_m[m] = squared_diffs / ratings_count

    best_m = min(
        brier_by_m,
        key=lambda m: (brier_by_m[m], m),
    )

    return best_m, brier_by_m


def test(
        ratings: RatingsBase,
        counts: MovieCounts,
        global_p: float,
        best_m: Optional[float]
) -> list[RatingBrierReportRow]:

    test_stats = get_rating_stats(ratings)

    rating_counts = {
        "known": 0,
        "new": 0,
    }

    global_errors = {
        "known": 0.0,
        "new": 0.0,
    }

    movie_errors = {
        "known": 0.0,
        "new": 0.0,
    }

    smoothed_errors = {
        "known": 0.0,
        "new": 0.0,
    }

    for movie_id, stats in test_stats.items():
        high, total = counts.get(movie_id, (0, 0))
        group = "known" if total else "new"
        rating_counts[group] += stats["movie_ratings_count"]

        global_error = calc_brier_error_sum(
            stats,
            global_p,
        )

        global_errors[group] += global_error

        if total:
            movie_errors[group] += calc_brier_error_sum(
                stats,
                high / total,
            )

            if best_m is not None:
                probability = compute_smoothed_high_rating_probability(
                    counts,
                    movie_id,
                    global_p,
                    best_m,
                )

                smoothed_errors[group] += calc_brier_error_sum(
                    stats,
                    probability,
                )
        else:
            movie_errors[group] += global_error
            smoothed_errors[group] += global_error

    report: list[RatingBrierReportRow] = []

    for group in ("all", "known", "new"):
        count = (
            sum(rating_counts.values())
            if group == "all"
            else rating_counts[group]
        )

        report.append(
            {
                "group": group,
                "rating_count": count,
                "global_brier": calc_group_error(
                    global_errors,
                    group,
                    count,
                ),
                "movie_brier": calc_group_error(
                    movie_errors,
                    group,
                    count,
                ),
                "smoothed_brier": calc_group_error(
                    smoothed_errors,
                    group,
                    count,
                )
                if best_m is not None
                else None,
            }
        )

    return report
