import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.movie_eda import (
    TEST_END,
    TEST_START,
    build_summary,
)


class MovieEdaTests(TestCase):
    def test_summary_definitions_and_cold_target_counts(self):

        with TemporaryDirectory() as folder:
            root = Path(folder)
            ratings = root / "ratings.csv"
            movies = root / "movies.csv"

            with ratings.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["userId", "movieId", "rating", "timestamp"])

                writer.writerows(
                    [
                        [1, 1, 5, 820454400],
                        [1, 1, 4, 820454401],
                        [2, 1, 3, 820454402],
                        [5001, 1, 5, 820454403],
                        [5002, 3, 3, 820454404],
                        [5001, 2, 5, TEST_START],
                        [5002, 4, 4, TEST_END - 1],
                        [5003, 2, 5, TEST_START + 1],
                    ]
                )

            with movies.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["movieId", "title", "genres"])

                writer.writerows(
                    [
                        [1, "A (1990)", "Drama|Comedy"],
                        [2, "B (1995)", "(no genres listed)"],
                        [3, "C (2001)", "Action"],
                        [4, "D (2005)", "Comedy"],
                    ]
                )

            report = build_summary(
                ratings,
                movies,
            )

            self.assertEqual(
                report["counts"]["rating_events"],
                8,
            )

            self.assertEqual(
                report["counts"]["users"],
                5,
            )

            self.assertEqual(
                report["counts"]["catalog_movies"],
                4,
            )

            self.assertEqual(
                report["counts"]["rated_movies"],
                4,
            )

            self.assertEqual(
                report["counts"]["unique_user_movie_pairs"],
                7,
            )

            self.assertAlmostEqual(
                report["counts"]["catalog_sparsity"],
                1 - 7 / 20,
            )

            self.assertEqual(
                sum(
                    row["events"]
                    for row in report["rating_distribution"]
                ),
                8,
            )

            self.assertEqual(
                sum(
                    row["users"]
                    for row in report["liked_movies_per_user"]["buckets"]
                ),
                5,
            )

            self.assertEqual(
                report["cold_test_targets"]["target_user_movie_pairs"],
                2,
            )

            self.assertEqual(
                report["cold_test_targets"]["distinct_users"],
                2,
            )

            self.assertEqual(
                report["cold_test_targets"]["distinct_movies"],
                2,
            )

            self.assertEqual(
                report["cold_test_targets"]["targets_without_genre"],
                1,
            )

            self.assertEqual(
                report["cold_test_targets"]["targets_with_genre"],
                1,
            )

            self.assertEqual(
                report["cold_test_targets"][
                    "median_future_ratings_per_target_movie"
                ],
                1.5,
            )

            self.assertEqual(
                {
                    row["year"]
                    for row in report["yearly_genre_preferences"]["rows"]
                },
                {1996},
            )

            self.assertEqual(
                sum(
                    row["high_rating_events"]
                    for row in report["yearly_genre_preferences"]["rows"]
                    if row["genre"] == "Drama"
                ),
                3,
            )

            json.dumps(
                report,
                allow_nan=False,
            )

            self.assertNotIn(
                "user_id",
                json.dumps(report),
            )


if __name__ == "__main__":
    import unittest

    unittest.main()
