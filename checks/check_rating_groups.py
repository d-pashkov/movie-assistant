from copy import deepcopy
from unittest import (
    TestCase,
)

from movie_assistant.datasets.data import split_ratings_by_movie_group
from movie_assistant.datasets.rating_stats import calc_stats_by_movie
from movie_assistant.schemas import MovieRatings


class RatingGroupTests(TestCase):
    def test_split_keeps_every_rating_and_preserves_inputs(self):

        stats = calc_stats_by_movie(
            [
                {
                    "movie_id": 20,
                    "rating": 2.0,
                    "timestamp": 1577836799,
                },
            ]
        )

        known_rating: MovieRatings = {
            "movie_id": 20,
            "rating": 3.0,
            "timestamp": 1577836800,
        }

        first_new: MovieRatings = {
            "movie_id": 30,
            "rating": 5.0,
            "timestamp": 1577836801,
        }

        second_new: MovieRatings = {
            "movie_id": 30,
            "rating": 3.5,
            "timestamp": 1577836802,
        }

        ratings: list[MovieRatings] = [
            first_new,
            known_rating,
            second_new,
            known_rating.copy(),
        ]

        original_ratings = deepcopy(ratings)
        original_stats = deepcopy(stats)

        known, new = split_ratings_by_movie_group(
            ratings,
            stats,
        )

        self.assertEqual(
            known,
            [original_ratings[1], original_ratings[3]],
        )

        self.assertEqual(
            new,
            [original_ratings[0], original_ratings[2]],
        )

        self.assertEqual(
            ratings,
            original_ratings,
        )

        self.assertEqual(
            stats,
            original_stats,
        )
