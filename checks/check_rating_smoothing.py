from math import isclose
from unittest import TestCase

from movie_assistant.datasets.data import split_by_timestamp
from movie_assistant.models.baselines import (
    compute_smoothed_high_rating_probability,
    test as evaluate_test,
    train,
    validate,
)
from movie_assistant.schemas import MovieRatings


VALIDATION_START = 1546300800
TEST_START = 1577836800


def rating(
        movie_id: int,
        score: float,
        timestamp: int = 0
) -> MovieRatings:

    return {
        "movie_id": movie_id,
        "rating": score,
        "timestamp": timestamp,
    }


class RatingSmoothingTests(TestCase):
    def assert_score(
            self,
            actual,
            expected
    ):

        self.assertTrue(
            isclose(
                actual,
                expected,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            f"actual={actual}, expected={expected}",
        )

    def test_invalid_probability_and_weight(self):

        for weight in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate(
                    [
                        rating(
                            1,
                            4.0,
                        )
                    ],
                    {1: (1, 1)},
                    0.5,
                    (weight,),
                )

        for probability in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                compute_smoothed_high_rating_probability(
                    {},
                    7,
                    probability,
                )

    def test_exact_boundaries_and_available_training_history(self):

        early_low = rating(
            1,
            3.5,
            VALIDATION_START - 1,
        )

        early_high = rating(
            2,
            4.0,
            VALIDATION_START - 2,
        )

        validation_boundary = rating(
            3,
            5.0,
            VALIDATION_START,
        )

        test_boundary = rating(
            4,
            5.0,
            TEST_START,
        )

        early, test_rows = split_by_timestamp(
            [test_boundary, early_low, validation_boundary, early_high],
            TEST_START,
        )

        training, validation_rows = split_by_timestamp(
            early,
            VALIDATION_START,
        )

        self.assertEqual(
            training,
            [early_low, early_high],
        )

        self.assertEqual(
            validation_rows,
            [validation_boundary],
        )

        self.assertEqual(
            test_rows,
            [test_boundary],
        )

        counts, global_p = train(training)

        self.assertEqual(
            counts,
            {
                1: (0, 1),
                2: (1, 1),
            },
        )

        self.assertEqual(
            global_p,
            1 / 2,
        )

        best_m, scores = validate(
            validation_rows,
            counts,
            global_p,
        )

        self.assertEqual(
            best_m,
            0,
        )

        self.assertEqual(
            scores,
            {
                0: 0.25,
                5: 0.25,
                20: 0.25,
                100: 0.25,
            },
        )

        final_counts, final_global_p = train(early)

        self.assertEqual(
            final_counts,
            {
                1: (0, 1),
                2: (1, 1),
                3: (1, 1),
            },
        )

        self.assert_score(
            final_global_p,
            2 / 3,
        )

        positive = evaluate_test(
            test_rows,
            final_counts,
            final_global_p,
            best_m,
        )

        negative = evaluate_test(
            [
                rating(
                    4,
                    3.5,
                    TEST_START,
                )
            ],
            final_counts,
            final_global_p,
            best_m,
        )

        self.assertEqual(
            positive[2]["group"],
            "new",
        )

        self.assertEqual(
            positive[2]["rating_count"],
            1,
        )

        self.assertEqual(
            negative[2]["rating_count"],
            1,
        )

        self.assert_score(
            positive[2]["smoothed_brier"],
            1 / 9,
        )

        self.assert_score(
            negative[2]["smoothed_brier"],
            4 / 9,
        )

    def test_validation_scores_each_rating_for_all_four_weights(self):

        counts, global_p = train(
            [
                rating(
                    1,
                    3.5,
                ),
                rating(
                    2,
                    4.0,
                ),
            ]
        )

        held_out = [
            rating(
                1,
                4.0,
            ),
            rating(
                1,
                2.0,
            ),
            rating(
                3,
                4.5,
            ),
        ]

        best_m, scores = validate(
            held_out,
            counts,
            global_p,
        )

        expected = {
            0: 5 / 12,
            5: 55 / 216,
            20: 1325 / 5292,
            100: 30605 / 122412,
        }

        self.assertEqual(
            set(scores),
            set(expected),
        )

        self.assertEqual(
            best_m,
            100,
        )

        for m, score in expected.items():
            with self.subTest(m=m):
                self.assert_score(
                    scores[m],
                    score,
                )

    def test_validation_prefers_the_smallest_weight_on_a_tie(self):

        counts, global_p = train(
            [
                rating(
                    1,
                    3.5,
                ),
                rating(
                    2,
                    4.0,
                ),
            ]
        )

        best_m, _ = validate(
            [
                rating(
                    3,
                    4.0,
                )
            ],
            counts,
            global_p,
            weights=(100, 20, 5, 0),
        )

        self.assertEqual(
            best_m,
            0,
        )

    def test_validation_decides_before_rounding(self):

        counts = {
            1: (500_000, 1_000_000),
            2: (499_998, 1_000_000),
        }

        global_p = 999_998 / 2_000_000

        best_m, scores = validate(
            [
                rating(
                    1,
                    3.5,
                )
            ],
            counts,
            global_p,
            weights=(0, 5),
        )

        self.assertLess(
            scores[5],
            scores[0],
        )

        self.assertEqual(
            round(scores[0], 9),
            round(scores[5], 9),
        )

        self.assertEqual(
            best_m,
            5,
        )

    def test_final_report_distinguishes_zero_high_from_no_history(self):

        counts, global_p = train(
            [
                rating(
                    1,
                    3.5,
                ),
                rating(
                    2,
                    4.0,
                ),
                rating(
                    3,
                    5.0,
                ),
                rating(
                    3,
                    2.0,
                ),
            ]
        )

        rows = [
            rating(
                1,
                4.0,
            ),
            rating(
                3,
                2.0,
            ),
            rating(
                4,
                4.0,
            ),
            rating(
                1,
                2.0,
            ),
        ]

        report_rows = evaluate_test(
            rows,
            counts,
            global_p,
            best_m=5,
        )

        report = {
            row["group"]: row
            for row in report_rows
        }

        expected = {
            "all": (4, 1 / 4, 3 / 8, 73 / 288),
            "known": (3, 1 / 4, 5 / 12, 55 / 216),
            "new": (1, 1 / 4, 1 / 4, 1 / 4),
        }

        self.assertEqual(
            set(report),
            set(expected),
        )

        for group, expected_row in expected.items():
            count, global_brier, raw_brier, smooth_brier = expected_row

            with self.subTest(group=group):
                row = report[group]

                self.assertEqual(
                    row["rating_count"],
                    count,
                )

                self.assert_score(
                    row["global_brier"],
                    global_brier,
                )

                self.assert_score(
                    row["movie_brier"],
                    raw_brier,
                )

                self.assert_score(
                    row["smoothed_brier"],
                    smooth_brier,
                )

    def test_empty_test_group_reports_no_errors(self):

        counts, global_p = train(
            [
                rating(
                    1,
                    4.0,
                )
            ]
        )

        _, _, new = evaluate_test(
            [
                rating(
                    1,
                    2.0,
                )
            ],
            counts,
            global_p,
            best_m=0,
        )

        self.assertEqual(
            new["rating_count"],
            0,
        )

        self.assertIsNone(new["global_brier"])
        self.assertIsNone(new["movie_brier"])
        self.assertIsNone(new["smoothed_brier"])
