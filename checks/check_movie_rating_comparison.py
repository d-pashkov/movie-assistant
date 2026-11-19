from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.data import split_by_timestamp
from movie_assistant.datasets.rating_stats import calc_stats_by_movie
from movie_assistant.evaluation.metrics import (
    compute_global_mean_rating,
    compute_global_rating_mse,
    compute_local_ratings_mse,
)
from movie_assistant.schemas import (
    MovieRatings,
    StatsByMovie,
)


def movie_stats(
        ratings: list[float],
        mean: float
) -> StatsByMovie:

    return {
        "movie_ratings_sum": sum(ratings),
        "movie_squared_ratings_sum": sum(rating**2 for rating in ratings),
        "rating_threshold": 4.0,
        "movie_high_ratings_count": sum(
            rating >= 4.0
            for rating in ratings
        ),
        "movie_ratings_count": len(ratings),
        "movie_ratings_mean": mean,
    }


class MovieRatingComparisonTests(TestCase):
    def setUp(self):

        self.train: list[MovieRatings] = [
            {
                "movie_id": 1,
                "rating": 5.0,
                "timestamp": 1577836797,
            },
            {
                "movie_id": 1,
                "rating": 5.0,
                "timestamp": 1577836798,
            },
            {
                "movie_id": 2,
                "rating": 2.0,
                "timestamp": 1577836799,
            },
        ]

        self.held_out: list[MovieRatings] = [
            {
                "movie_id": 2,
                "rating": 2.0,
                "timestamp": 1577836800,
            },
            {
                "movie_id": 3,
                "rating": 5.0,
                "timestamp": 1577836801,
            },
        ]

        self.training_stats: dict[int, StatsByMovie] = {
            1: movie_stats(
                [5.0, 5.0],
                5.0,
            ),
            2: movie_stats(
                [2.0],
                2.0,
            ),
        }

    def test_global_mse_uses_training_mean(self):

        prediction = compute_global_mean_rating(self.train)

        self.assertEqual(
            prediction,
            4.0,
        )

        result = compute_global_rating_mse(
            self.held_out,
            prediction,
        )

        self.assertEqual(
            result,
            2.5,
        )

    def test_movie_mse_with_frozen_predictions(self):

        result = compute_local_ratings_mse(
            self.held_out,
            self.training_stats,
            4.0,
        )

        self.assertEqual(
            result,
            0.5,
        )

    def test_both_mse_use_statistics_from_the_split_training_rows(self):

        train, held_out = split_by_timestamp(
            self.train + self.held_out,
            1577836800,
        )

        prediction = compute_global_mean_rating(train)

        self.assertEqual(
            prediction,
            4.0,
        )

        stats = calc_stats_by_movie(train)

        self.assertNotIn(
            3,
            stats,
        )

        global_mse = compute_global_rating_mse(
            held_out,
            prediction,
        )

        movie_mse = compute_local_ratings_mse(
            held_out,
            stats,
            prediction,
        )

        self.assertEqual(
            (global_mse, movie_mse),
            (2.5, 0.5),
        )

    def test_movie_mse_with_changed_answers_and_same_predictions(self):

        changed_ratings: list[MovieRatings] = [
            {
                **row,
                "rating": rating,
            }
            for row, rating in zip(
                self.held_out,
                (4.0, 1.0),
            )
        ]

        result = compute_local_ratings_mse(
            changed_ratings,
            self.training_stats,
            4.0,
        )

        self.assertEqual(
            result,
            6.5,
        )

    def test_repeated_known_movies_count_per_row(self):

        ratings: list[MovieRatings] = [
            {
                "movie_id": 1,
                "rating": 4.0,
                "timestamp": 1577836800,
            },
            {
                "movie_id": 2,
                "rating": 4.0,
                "timestamp": 1577836801,
            },
            {
                "movie_id": 1,
                "rating": 2.0,
                "timestamp": 1577836801,
            },
        ]

        result = compute_local_ratings_mse(
            ratings,
            self.training_stats,
            4.0,
        )

        self.assertIsInstance(
            result,
            float,
        )

        if result is None:
            self.fail("MSE is None for non-empty ratings")

        self.assertAlmostEqual(
            result,
            14 / 3,
        )


if __name__ == "__main__":
    main()
