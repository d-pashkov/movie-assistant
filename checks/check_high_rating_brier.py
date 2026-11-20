from ast import literal_eval
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from movie_assistant.datasets.rating_stats import (
    calc_num_of_ratings,
    calc_stats_by_movie,
)
from movie_assistant.evaluation.metrics import compute_brier_score
from movie_assistant.schemas import MovieRatings


class HighRatingBrierTests(TestCase):
    def test_training_counts_include_threshold_and_count_ratings(self):

        stats = calc_stats_by_movie(
            [
                {
                    "movie_id": 1,
                    "rating": 3.5,
                    "timestamp": 1,
                },
                {
                    "movie_id": 2,
                    "rating": 4.0,
                    "timestamp": 2,
                },
                {
                    "movie_id": 2,
                    "rating": 5.0,
                    "timestamp": 3,
                },
            ]
        )

        self.assertEqual(
            stats[1]["movie_high_ratings_count"],
            0,
        )

        self.assertEqual(
            stats[2]["movie_high_ratings_count"],
            2,
        )

        self.assertEqual(
            calc_num_of_ratings(stats),
            (3, 2),
        )

    def test_probability_zero_and_missing_movie_use_different_rules(self):

        ratings: list[MovieRatings] = [
            {
                "movie_id": 1,
                "rating": 4.0,
                "timestamp": 3,
            },
            {
                "movie_id": 3,
                "rating": 3.5,
                "timestamp": 4,
            },
        ]

        self.assertEqual(
            compute_brier_score(
                ratings,
                0.25,
            ),
            5 / 16,
        )

        self.assertEqual(
            compute_brier_score(
                ratings,
                0.25,
                movie_probabilities={1: 0.0},
            ),
            17 / 32,
        )

    def test_empty_group_has_no_brier_score(self):

        self.assertIsNone(
            compute_brier_score(
                [],
                0.25,
            )
        )

        self.assertIsNone(
            compute_brier_score(
                [],
                0.25,
                movie_probabilities={1: 0.0},
            )
        )

    def test_compact_stats_keep_each_rating_in_the_score(self):

        ratings: list[MovieRatings] = [
            {
                "movie_id": 10,
                "rating": 2.0,
                "timestamp": 1,
            },
            {
                "movie_id": 10,
                "rating": 5.0,
                "timestamp": 2,
            },
            {
                "movie_id": 10,
                "rating": 4.0,
                "timestamp": 3,
            },
            {
                "movie_id": 20,
                "rating": 3.0,
                "timestamp": 4,
            },
        ]

        stats = calc_stats_by_movie(ratings)

        self.assertNotIn(
            "movie_ratings_arr",
            stats[10],
        )

        self.assertNotIn(
            "movie_high_ratings_arr",
            stats[10],
        )

        self.assertEqual(
            stats[10]["movie_ratings_sum"],
            11,
        )

        self.assertEqual(
            stats[10]["movie_squared_ratings_sum"],
            45,
        )

        self.assertEqual(
            compute_brier_score(
                stats,
                0.25,
                movie_probabilities={10: 0.5},
            ),
            (3 * 0.5**2 + 0.25**2) / 4,
        )

    def test_changing_the_threshold_requires_new_counts(self):

        ratings: list[MovieRatings] = [
            {
                "movie_id": 1,
                "rating": 4.0,
                "timestamp": 1,
            },
            {
                "movie_id": 1,
                "rating": 4.5,
                "timestamp": 2,
            },
        ]

        stats = calc_stats_by_movie(
            ratings,
            rating_threshold=4.5,
        )

        self.assertEqual(
            compute_brier_score(
                stats,
                1.0,
                rating_threshold=4.5,
            ),
            0.5,
        )

        with self.assertRaises(ValueError):
            compute_brier_score(
                stats,
                1.0,
                rating_threshold=4.0,
            )

    def test_entry_point_reports_training_totals_and_three_test_groups(self):

        source = Path(__file__).resolve().parents[1] / "main.py"

        with TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            data.mkdir()

            (data / "movies.csv").write_text(
                "movieId,title,genres\n1,A,Drama\n2,B,Drama\n3,C,Comedy\n",
                encoding="utf-8",
            )

            (data / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "7,1,4.0,1577836800\n"
                "1,1,3.5,1577836799\n"
                "2,2,4.0,1577836798\n"
                "3,3,3.5,1577836801\n"
                "4,1,2.0,1577836802\n"
                "5,2,2.0,1577836803\n",
                encoding="utf-8",
            )

            result = run(
                [
                    sys.executable,
                    "-B",
                    str(source),
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        output_lines = result.stdout.splitlines()

        self.assertEqual(
            len(output_lines),
            9,
        )

        rows = [
            literal_eval(line)
            for line in output_lines[:-2]
        ]

        self.assertEqual(
            output_lines[-2],
            "MSE общей средней: 1.5625",
        )

        self.assertEqual(
            output_lines[-1],
            "MSE по фильму: 1.640625",
        )

        self.assertEqual(
            rows[0],
            {
                "train_rating_count": 2,
                "train_high_rating_count": 1,
                "global_high_rating_probability": 0.5,
            },
        )

        report = {
            row["group"]: (
                row["rating_count"],
                row["global_brier"],
                row["movie_brier"],
            )
            for row in rows
            if isinstance(row, dict) and "global_brier" in row
        }

        self.assertEqual(
            report,
            {
                "all": (4, 0.25, 0.5625),
                "known": (3, 0.25, 0.666666667),
                "new": (1, 0.25, 0.25),
            },
        )
