from copy import deepcopy
from unittest import (
    TestCase,
    main,
)

from movie_assistant.evaluation.metrics import compute_global_rating_mse
from movie_assistant.schemas import MovieRatings


def rating_rows(
        ratings,
        movie_ids
):

    rows: list[MovieRatings] = [
        {
            "movie_id": movie_id,
            "rating": rating,
            "timestamp": 1577836800 + position,
        }
        for position, (movie_id, rating) in enumerate(
            zip(
                movie_ids,
                ratings,
            )
        )
    ]

    return rows


class RatingMseTests(TestCase):
    def test_held_out_ratings(self):

        held_out = rating_rows(
            [2.0, 5.0],
            [2, 3],
        )

        result = compute_global_rating_mse(
            held_out,
            4.0,
        )

        self.assertIs(
            type(result),
            float,
        )

        self.assertEqual(
            result,
            2.5,
        )

    def test_changed_rating_with_same_prediction(self):

        held_out = rating_rows(
            [4.0, 5.0],
            [2, 3],
        )

        self.assertEqual(
            compute_global_rating_mse(
                held_out,
                4.0,
            ),
            0.5,
        )

    def test_exact_fractional_prediction(self):

        held_out = rating_rows(
            [3.5, 3.5],
            [2, 3],
        )

        self.assertEqual(
            compute_global_rating_mse(
                held_out,
                3.5,
            ),
            0.0,
        )

    def test_each_row_counts_and_input_is_preserved(self):

        held_out = rating_rows(
            [2.0, 5.0, 2.0],
            [1, 2, 1],
        )

        before = deepcopy(held_out)

        result = compute_global_rating_mse(
            held_out,
            4.0,
        )

        self.assertEqual(
            held_out,
            before,
        )

        self.assertEqual(
            result,
            3.0,
        )


if __name__ == "__main__":
    main()
