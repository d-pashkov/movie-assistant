from copy import deepcopy
from unittest import (
    TestCase,
    main,
)

from movie_assistant.evaluation.metrics import compute_global_mean_rating
from movie_assistant.schemas import MovieRatings


def training_ratings() -> list[MovieRatings]:

    return [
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


class GlobalMeanRatingTests(TestCase):
    def test_each_user_rating_counts_once(self):

        result = compute_global_mean_rating(training_ratings())

        self.assertEqual(
            result,
            4.0,
        )

        self.assertIsInstance(
            result,
            float,
        )

    def test_empty_training(self):

        with self.assertRaises(ValueError):
            compute_global_mean_rating([])

    def test_fractional_ratings(self):

        train: list[MovieRatings] = [
            {
                **row,
                "rating": rating,
            }
            for row, rating in zip(
                training_ratings()[:2],
                (1.5, 3.0),
            )
        ]

        result = compute_global_mean_rating(train)

        self.assertEqual(
            result,
            2.25,
        )

        self.assertIsInstance(
            result,
            float,
        )

    def test_input_preserved(self):

        train = training_ratings()
        before = deepcopy(train)

        compute_global_mean_rating(train)

        self.assertEqual(
            train,
            before,
        )


if __name__ == "__main__":
    main()
