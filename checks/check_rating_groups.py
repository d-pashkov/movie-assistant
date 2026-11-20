from ast import literal_eval
from copy import deepcopy
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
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


class RatingGroupReportTests(TestCase):
    def run_comparison(
            self,
            held_out
    ):

        project_root = Path(__file__).resolve().parents[1]

        with TemporaryDirectory() as root:
            data = Path(root) / "data"
            data.mkdir()

            (data / "movies.csv").write_text(
                "movieId,title,genres\n10,A,Drama\n20,B,Drama\n30,C,Comedy\n",
                encoding="utf-8",
            )

            (data / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "1,10,5.0,1577836797\n"
                + "".join(held_out)
                + "2,10,5.0,1577836798\n"
                "1,20,2.0,1577836799\n",
                encoding="utf-8",
            )

            result = run(
                [
                    sys.executable,
                    "-B",
                    str(project_root / "main.py"),
                ],
                cwd=root,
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

        self.assertGreaterEqual(
            len(output_lines),
            2,
        )

        report = [
            literal_eval(line)
            for line in output_lines[:-2]
        ]

        report = [
            row
            for row in report
            if isinstance(row, dict) and "global_mse" in row
        ]

        totals = [
            self.parse_mse_line(
                output_lines[-2],
                "MSE общей средней:",
            ),
            self.parse_mse_line(
                output_lines[-1],
                "MSE по фильму:",
            ),
        ]

        self.assertEqual(
            len(report),
            2,
        )

        self.assertEqual(
            {row["group"] for row in report},
            {"known", "new"},
        )

        return {
            row["group"]: row
            for row in report
        }, totals

    def parse_mse_line(
            self,
            line: str,
            label: str
    ) -> float | None:

        self.assertTrue(
            line.startswith(f"{label} "),
            line,
        )

        value = literal_eval(line.removeprefix(label).strip())

        self.assertTrue(
            value is None or isinstance(value, (int, float)),
            line,
        )

        return float(value) if value is not None else None

    def assert_group(
            self,
            report,
            group,
            count,
            global_mse,
            local_mse
    ):

        self.assertEqual(
            report[group]["rating_count"],
            count,
        )

        self.assertEqual(
            report[group]["global_mse"],
            global_mse,
        )

        self.assertEqual(
            report[group]["local_mse"],
            local_mse,
        )

    def test_full_report_on_interleaved_csv_rows(self):

        report, totals = self.run_comparison(
            (
                "2,20,2.0,1577836800\n",
                "3,30,5.0,1577836801\n",
                "4,20,3.0,1577836802\n",
            )
        )

        self.assert_group(
            report,
            "known",
            2,
            2.5,
            0.5,
        )

        self.assert_group(
            report,
            "new",
            1,
            1.0,
            1.0,
        )

        self.assertEqual(
            totals,
            [2.0, 2 / 3],
        )

        total_count = sum(
            row["rating_count"]
            for row in report.values()
        )

        self.assertEqual(
            total_count,
            3,
        )

        for metric, total in zip(
            ("global_mse", "local_mse"),
            totals,
        ):
            if total is None:
                self.fail(f"{metric} is None for non-empty test ratings")

            weighted = (
                sum(
                    row[metric] * row["rating_count"]
                    for row in report.values()
                )
                / total_count
            )

            self.assertAlmostEqual(
                weighted,
                total,
            )

    def test_empty_new_group(self):

        report, totals = self.run_comparison(("2,20,2.0,1577836800\n",))

        self.assert_group(
            report,
            "known",
            1,
            4.0,
            0.0,
        )

        self.assert_group(
            report,
            "new",
            0,
            None,
            None,
        )

        self.assertEqual(
            totals,
            [4.0, 0.0],
        )

    def test_empty_known_group(self):

        report, totals = self.run_comparison(("3,30,5.0,1577836800\n",))

        self.assert_group(
            report,
            "known",
            0,
            None,
            None,
        )

        self.assert_group(
            report,
            "new",
            1,
            1.0,
            1.0,
        )

        self.assertEqual(
            totals,
            [1.0, 1.0],
        )

    def test_empty_test_set(self):

        report, totals = self.run_comparison(())

        self.assert_group(
            report,
            "known",
            0,
            None,
            None,
        )

        self.assert_group(
            report,
            "new",
            0,
            None,
            None,
        )

        self.assertEqual(
            totals,
            [None, None],
        )


if __name__ == "__main__":
    main()
