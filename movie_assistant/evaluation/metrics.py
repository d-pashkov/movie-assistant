from math import (
    fsum,
)
from typing import Optional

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
