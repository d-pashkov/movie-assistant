from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from movie_assistant.evaluation.experiments import run_rating_experiment
from scripts.compare_smoothing import compare_smoothing


class SmoothingGroupTests(TestCase):
    def test_group_uses_final_history_and_counts_events(self):

        with TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.csv"

            rows = ["userId,movieId,rating,timestamp"]
            rows.extend(f"{i},10,5,100" for i in range(5))
            rows.extend(f"{i},20,3,100" for i in range(5))
            rows.extend(["6,20,3,1546300800", "7,30,4,1546300800"])

            rows.extend(
                f"{i},{movie},5,1577836800"
                for i, movie in enumerate([10, 10, 20, 30, 40])
            )

            path.write_text(
                "\n".join(rows),
                encoding="utf-8",
            )

            overall, group = compare_smoothing(
                str(path),
                2,
            )

            self.assertEqual(
                overall,
                run_rating_experiment(
                    str(path),
                    2,
                )["brier"][0],
            )

            self.assertEqual(
                overall["rating_count"],
                5,
            )

            self.assertEqual(
                group["rating_count"],
                3,
            )

            self.assertEqual(
                group["movie_brier"],
                0,
            )

            self.assertEqual(
                group["global_brier"],
                0.25,
            )

    def test_no_validation_has_no_comparison(self):

        with TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.csv"

            path.write_text(
                "userId,movieId,rating,timestamp\n1,10,5,100\n",
                encoding="utf-8",
            )

            self.assertIsNone(
                run_rating_experiment(str(path))["selection"]["best_m"]
            )

            with self.assertRaises(ValueError):
                compare_smoothing(str(path))
