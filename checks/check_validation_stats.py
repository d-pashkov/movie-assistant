from copy import deepcopy
from unittest import TestCase

from movie_assistant.datasets.rating_stats import (
    add_validation_stats,
    calc_stats_by_movie,
)
from movie_assistant.schemas import MovieRatings


class ValidationStatsTests(TestCase):
    def test_incompatible_thresholds_do_not_change_training(self):

        rows: list[MovieRatings] = [
            {
                "movie_id": 1,
                "rating": 4.0,
                "timestamp": 10,
            },
            {
                "movie_id": 2,
                "rating": 4.0,
                "timestamp": 11,
            },
        ]

        train = calc_stats_by_movie(rows[:1])
        validation = calc_stats_by_movie(rows)

        validation[2] = calc_stats_by_movie(
            rows[1:],
            rating_threshold=5.0,
        )[2]

        before = deepcopy(train)

        with self.assertRaises(ValueError):
            add_validation_stats(
                train,
                validation,
            )

        self.assertEqual(
            train,
            before,
        )

    def test_cannot_add_period_to_itself(self):

        train = calc_stats_by_movie(
            [
                {
                    "movie_id": 1,
                    "rating": 4.0,
                    "timestamp": 1,
                }
            ]
        )

        with self.assertRaises(ValueError):
            add_validation_stats(
                train,
                train,
            )

        self.assertEqual(
            train[1]["movie_ratings_count"],
            1,
        )
