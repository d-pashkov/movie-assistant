import numpy as np
import pandas as pd
from typing import Union

from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    VALIDATION_START,
    TEST_START,
    read_ratings_batches,
)
from movie_assistant.schemas import (
    MovieRatings,
    RatingTotals,
    StatsByMovie,
)


RatingsBase = Union[list[MovieRatings], dict[int, StatsByMovie]]


def _add_movie_stats(
        stats_by_movies: dict[int, StatsByMovie],
        movie_id: int,
        ratings_count: int,
        high_ratings_count: int,
        ratings_sum: float,
        squared_ratings_sum: float,
        rating_threshold: float = RATING_THRESHOLD
) -> None:

    stats = stats_by_movies.get(movie_id)

    if stats is None:
        stats_by_movies[movie_id] = {
            "movie_ratings_count": ratings_count,
            "movie_high_ratings_count": high_ratings_count,
            "movie_ratings_sum": ratings_sum,
            "movie_squared_ratings_sum": squared_ratings_sum,
            "movie_ratings_mean": 0.0,
            "rating_threshold": rating_threshold,
        }
    else:
        stats["movie_ratings_count"] += ratings_count
        stats["movie_high_ratings_count"] += high_ratings_count
        stats["movie_ratings_sum"] += ratings_sum
        stats["movie_squared_ratings_sum"] += squared_ratings_sum


def _calc_movie_means(
        stats_by_movies: dict[int, StatsByMovie]
) -> None:

    for stats in stats_by_movies.values():
        stats["movie_ratings_mean"] = (
            stats["movie_ratings_sum"] / stats["movie_ratings_count"]
        )


def calc_stats_by_movie(
        ratings_base: list[MovieRatings],
        rating_threshold: float = RATING_THRESHOLD
) -> dict[int, StatsByMovie]:

    stats_by_movies: dict[int, StatsByMovie] = {}

    for row in ratings_base:
        rating = row["rating"]

        _add_movie_stats(
            stats_by_movies,
            row["movie_id"],
            1,
            int(rating >= rating_threshold),
            rating,
            rating * rating,
            rating_threshold,
        )

    _calc_movie_means(stats_by_movies)

    return stats_by_movies


def get_rating_stats(
        ratings_base: RatingsBase
) -> dict[int, StatsByMovie]:

    if isinstance(ratings_base, dict):
        return ratings_base

    return calc_stats_by_movie(ratings_base)


def calc_num_of_ratings(
        stats_by_movies: dict[int, StatsByMovie]
) -> RatingTotals:

    num_of_ratings = 0
    num_of_high_ratings = 0

    for stats in stats_by_movies.values():
        num_of_ratings += stats["movie_ratings_count"]
        num_of_high_ratings += stats["movie_high_ratings_count"]

    return RatingTotals(
        num_of_ratings,
        num_of_high_ratings,
    )


def add_validation_stats(
        train_stats: dict[int, StatsByMovie],
        validation_stats: dict[int, StatsByMovie]
) -> None:

    if train_stats is validation_stats and train_stats:
        raise ValueError("Нельзя повторно добавить одну и ту же сводку")

    threshold = None

    for period in (train_stats, validation_stats):
        for stats in period.values():
            if threshold is None:
                threshold = stats["rating_threshold"]
            elif stats["rating_threshold"] != threshold:
                raise ValueError(
                    "Пороги высокой оценки в сводках должны совпадать"
                )

    for movie_id, stats in validation_stats.items():
        _add_movie_stats(
            train_stats,
            movie_id,
            stats["movie_ratings_count"],
            stats["movie_high_ratings_count"],
            stats["movie_ratings_sum"],
            stats["movie_squared_ratings_sum"],
            stats["rating_threshold"],
        )

        movie_stats = train_stats[movie_id]

        movie_stats["movie_ratings_mean"] = (
            movie_stats["movie_ratings_sum"]
            / movie_stats["movie_ratings_count"]
        )


def calc_stats_by_period(
        path: str,
        batch_size: int
) -> tuple[
    dict[int, StatsByMovie], dict[int, StatsByMovie], dict[int, StatsByMovie]
]:

    train_stats: dict[int, StatsByMovie] = {}
    validation_stats: dict[int, StatsByMovie] = {}
    test_stats: dict[int, StatsByMovie] = {}

    stats_by_period = train_stats, validation_stats, test_stats
    periods_count = len(stats_by_period)

    # оси массива — фильм, период, статистика оценок
    totals = np.empty((0, periods_count, 4))

    movie_indices: dict[int, int] = {}

    for ratings_df in read_ratings_batches(
        path,
        batch_size,
    ):
        timestamps = ratings_df["timestamp"].to_numpy()
        ratings = ratings_df["rating"].to_numpy()

        # train = 0, validation = 1, test = 2
        periods = (timestamps >= VALIDATION_START).astype(np.int8)
        periods += timestamps >= TEST_START

        batch_indices, movie_ids = pd.factorize(
            ratings_df["movieId"],
            sort=False,
        )

        indices = np.fromiter(
            (
                movie_indices.setdefault(
                    movie_id,
                    len(movie_indices),
                )
                for movie_id in movie_ids.tolist()
            ),
            dtype=np.intp,
            count=len(movie_ids),
        )

        if len(movie_indices) > len(totals):
            new_size = max(len(movie_indices), 2 * len(totals))

            totals = np.pad(
                totals,
                ((0, new_size - len(totals)), (0, 0), (0, 0)),
            )

        groups = batch_indices * periods_count + periods
        groups_count = len(movie_ids) * periods_count

        values = None, ratings >= RATING_THRESHOLD, ratings, ratings * ratings

        for column, weights in enumerate(values):
            sums = np.bincount(
                groups,
                weights=weights,
                minlength=groups_count,
            )

            totals[indices, :, column] += sums.reshape(
                -1,
                periods_count,
            )

    for movie_id, index in movie_indices.items():
        for period, stats_by_movies in enumerate(stats_by_period):
            count, high_count, ratings_sum, squared_sum = totals[index, period]

            if count:
                _add_movie_stats(
                    stats_by_movies,
                    movie_id,
                    int(count),
                    int(high_count),
                    float(ratings_sum),
                    float(squared_sum),
                )

    for stats_by_movies in stats_by_period:
        _calc_movie_means(stats_by_movies)

    return stats_by_period
