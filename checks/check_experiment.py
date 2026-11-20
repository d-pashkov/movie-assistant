from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.catalog import get_top_rated_movies
from movie_assistant.evaluation.experiments import run_rating_experiment
from movie_assistant.schemas import (
    MovieWithRatings,
    RatingBrierReportRow,
    RatingMseReportRow,
    RatingExperiment,
)


VALIDATION_START = 1546300800
TEST_START = 1577836800
MOVIE_A = 17
MOVIE_B = 3
MOVIE_C = 4_294_967_311
MOVIE_D = 52
MOVIE_E = 1_000_003

RATINGS = [
    (MOVIE_A, 4.0, TEST_START),
    (MOVIE_B, 4.0, VALIDATION_START - 2),
    (MOVIE_C, 5.0, TEST_START - 1),
    (MOVIE_D, 2.0, TEST_START + 1),
    (MOVIE_A, 2.0, VALIDATION_START - 1),
    (MOVIE_C, 3.0, TEST_START + 2),
    (MOVIE_A, 4.0, VALIDATION_START),
    (MOVIE_B, 4.0, VALIDATION_START - 3),
    (MOVIE_E, 4.0, TEST_START + 1),
    (MOVIE_E, 2.0, VALIDATION_START - 1),
    (MOVIE_D, 5.0, TEST_START + 3),
]


class RatingExperimentTests(TestCase):
    def run_experiment(
            self,
            ratings: list[tuple[int, float, int]],
            batch_size: int
    ) -> RatingExperiment:

        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.csv"

            path.write_text(
                "userId,movieId,rating,timestamp\n"
                + "".join(
                    f"{user_id},{movie_id},{rating},{timestamp}\n"
                    for user_id, (movie_id, rating, timestamp) in enumerate(
                        ratings, 1
                    )
                ),
                encoding="utf-8",
            )

            return run_rating_experiment(
                str(path),
                batch_size=batch_size,
            )

    def assert_report(
            self,
            rows: list[RatingBrierReportRow] | list[RatingMseReportRow],
            expected: dict[str, dict[str, int | float | None]]
    ) -> None:

        self.assertEqual(
            [row["group"] for row in rows],
            list(expected),
        )

        for row in rows:
            with self.subTest(group=row["group"]):
                group_expected = expected[row["group"]]

                self.assertEqual(
                    row.keys(),
                    group_expected.keys() | {"group"},
                )

                self.assertEqual(
                    row["rating_count"],
                    group_expected["rating_count"],
                )

                for metric, value in group_expected.items():
                    if metric == "rating_count":
                        continue

                    actual = row[metric]

                    if value is None:
                        self.assertIsNone(actual)
                    else:
                        if actual is None:
                            self.fail(
                                f"{metric} is None for group {row['group']}"
                            )

                        self.assertAlmostEqual(
                            actual,
                            value,
                            places=12,
                        )

    def test_picks_weight_and_reports_full_results_across_batch_sizes(self):

        final_prior = 2 / 3
        p_a = (1 + 100 * final_prior) / 102
        p_c = (1 + 100 * final_prior) / 101
        p_e = 100 * final_prior / 101

        known_error = (1 - p_a) ** 2 + p_c**2 + (1 - p_e) ** 2

        expected_brier = {
            "all": {
                "rating_count": 5,
                "global_brier": 11 / 45,
                "movie_brier": 101 / 180,
                "smoothed_brier": (known_error + 5 / 9) / 5,
            },
            "known": {
                "rating_count": 3,
                "global_brier": 2 / 9,
                "movie_brier": 3 / 4,
                "smoothed_brier": known_error / 3,
            },
            "new": {
                "rating_count": 2,
                "global_brier": 5 / 18,
                "movie_brier": 5 / 18,
                "smoothed_brier": 5 / 18,
            },
        }

        expected_mse = {
            "all": {
                "rating_count": 5,
                "global_mse": 1.05,
                "local_mse": 2.7,
            },
            "known": {
                "rating_count": 3,
                "global_mse": 0.25,
                "local_mse": 3.0,
            },
            "new": {
                "rating_count": 2,
                "global_mse": 2.25,
                "local_mse": 2.25,
            },
        }

        for batch_size in (1, 2, 4, 20):
            with self.subTest(batch_size=batch_size):
                result = self.run_experiment(
                    RATINGS,
                    batch_size,
                )

                self.assertEqual(
                    result["training"],
                    {
                        "train_rating_count": 6,
                        "train_high_rating_count": 4,
                        "global_high_rating_probability": final_prior,
                    },
                )

                selection = result["selection"]

                self.assertEqual(
                    selection["training_rating_count"],
                    4,
                )

                self.assertEqual(
                    selection["validation_rating_count"],
                    2,
                )

                self.assertEqual(
                    selection["test_rating_count"],
                    5,
                )

                self.assertEqual(
                    selection["best_m"],
                    100,
                )

                self.assertEqual(
                    set(selection["validation_brier_by_m"]),
                    {0, 5, 20, 100},
                )

                for weight, score in selection[
                    "validation_brier_by_m"
                ].items():
                    p = (weight * 0.5) / (1 + weight)

                    if score is None:
                        self.fail(
                            f"Validation score for weight {weight} is None"
                        )

                    self.assertAlmostEqual(
                        score,
                        ((1 - p) ** 2 + 0.25) / 2,
                        places=12,
                    )

                self.assert_report(
                    result["brier"],
                    expected_brier,
                )

                self.assert_report(
                    result["mse"],
                    expected_mse,
                )

    def test_changing_only_test_labels_cannot_change_training_or_selection(
            self
    ):

        changed_ratings = [
            (movie_id, 2.0 if timestamp >= TEST_START else rating, timestamp)
            for movie_id, rating, timestamp in RATINGS
        ]

        original = self.run_experiment(
            RATINGS,
            batch_size=2,
        )

        changed = self.run_experiment(
            changed_ratings,
            batch_size=2,
        )

        self.assertEqual(
            changed["training"],
            original["training"],
        )

        self.assertEqual(
            changed["selection"],
            original["selection"],
        )

        self.assertNotEqual(
            changed["brier"],
            original["brier"],
        )

        self.assertNotEqual(
            changed["mse"],
            original["mse"],
        )

    def test_no_history_before_the_test(self):

        with self.assertRaises(ValueError):
            self.run_experiment(
                [(MOVIE_C, 5.0, TEST_START)],
                batch_size=1,
            )

    def test_empty_test_has_no_scores(self):

        result = self.run_experiment(
            [
                (MOVIE_A, 4.0, VALIDATION_START - 1),
                (MOVIE_B, 2.0, VALIDATION_START),
            ],
            batch_size=1,
        )

        self.assertEqual(
            result["selection"]["best_m"],
            0,
        )

        self.assertEqual(
            result["selection"]["test_rating_count"],
            0,
        )

        for row in result["brier"] + result["mse"]:
            self.assertEqual(
                row["rating_count"],
                0,
            )

            for key, value in row.items():
                if key not in ("rating_count", "group"):
                    self.assertIsNone(value)

    def test_empty_validation_keeps_the_baselines(self):

        result = self.run_experiment(
            [
                (MOVIE_C, 4.0, VALIDATION_START - 1),
                (MOVIE_C, 2.5, TEST_START),
            ],
            batch_size=1,
        )

        self.assertEqual(
            result["selection"]["validation_rating_count"],
            0,
        )

        self.assertIsNone(result["selection"]["best_m"])

        self.assertEqual(
            result["selection"]["validation_brier_by_m"],
            {
                0: None,
                5: None,
                20: None,
                100: None,
            },
        )

        expected_baseline = {
            "rating_count": 1,
            "global_brier": 1.0,
            "movie_brier": 1.0,
            "smoothed_brier": None,
        }

        self.assert_report(
            result["brier"],
            {
                "all": expected_baseline,
                "known": expected_baseline,
                "new": {
                    "rating_count": 0,
                    "global_brier": None,
                    "movie_brier": None,
                    "smoothed_brier": None,
                },
            },
        )


class TopRatedMoviesTests(TestCase):
    def test_top_k_matches_stable_sort_with_many_ties(self):

        movies: list[MovieWithRatings] = []

        for index in range(900):
            count = 2 if index % 8 == 0 else 10
            mean = None if index % 13 == 0 else 5.0 - (index % 3) * 0.5

            movies.append(
                {
                    "movie_id": 1000 - index,
                    "title": f"Movie {index}",
                    "year": None,
                    "genres": [],
                    "movie_ratings_count": count,
                    "movie_ratings_mean": mean,
                }
            )

        eligible = [
            movie
            for movie in movies
            if movie["movie_ratings_count"] >= 10
            and movie["movie_ratings_mean"] is not None
        ]

        expected = sorted(
            eligible,
            key=lambda movie: cast(float, movie["movie_ratings_mean"]),
            reverse=True,
        )

        for limit in (0, 1, 7, 90, 220, 900):
            with self.subTest(limit=limit):
                self.assertEqual(
                    get_top_rated_movies(
                        movies,
                        10,
                        limit,
                    ),
                    expected[:limit],
                )


if __name__ == "__main__":
    main()
