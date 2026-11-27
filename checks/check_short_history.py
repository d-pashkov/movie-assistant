import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from movie_assistant.evaluation.experiments import evaluate_recommendations
from scripts import compare_short_history
from scripts.compare_short_history import (
    paired_intervals,
    select_short_history_users,
)


class ShortHistoryTests(TestCase):
    def test_group_uses_distinct_historical_likes(self):

        with TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.csv"
            rows = ["userId,movieId,rating,timestamp"]

            for user_id in (1, 2, 3):
                rows.extend(
                    f"{user_id},{i},4.0,99"
                    for i in range(
                        {
                            1: 1,
                            2: 5,
                            3: 6,
                        }[user_id]
                    )
                )

            rows.extend(
                [
                    "3,6,5.0,99",
                    "2,0,5.0,99",
                    "2,7,5.0,1577836800",
                    "4,1,3.5,99",
                    "5,2,4,1577836800",
                ]
            )

            path.write_text(
                "\n".join(rows),
                encoding="utf-8",
            )

            for size in (1, 7, 100):
                self.assertEqual(
                    select_short_history_users(
                        str(path),
                        size,
                    ),
                    {1, 2},
                )

    def test_paired_differences(self):

        rated = {
            1: set(),
            2: set(),
            3: set(),
        }

        future = {
            1: {10},
            2: {20},
            3: set(),
        }

        catalog = {
            10: 1,
            20: 1,
        }

        baseline = evaluate_recommendations(
            recommendations_by_user={
                1: [20],
                2: [10],
                3: [],
            },
            rated_movies_by_user=rated,
            validation_high_rated_movies_by_user=future,
            movie_popularity=catalog,
            K=1,
        )

        personal = evaluate_recommendations(
            recommendations_by_user={
                1: [10],
                2: [20],
                3: [],
            },
            rated_movies_by_user=rated,
            validation_high_rated_movies_by_user=future,
            movie_popularity=catalog,
            K=1,
        )

        intervals = paired_intervals(
            baseline,
            personal,
        )

        self.assertEqual(
            intervals["users_count"],
            2,
        )

        for metric in (intervals["ndcg"], intervals["recall"]):
            if metric is None:
                self.fail("Обе метрики определены на двух парах")

            self.assertEqual(
                metric["mean_difference"],
                1,
            )

            self.assertEqual(
                metric["interval_95"],
                [1, 1],
            )

    def test_pairing_uses_ids_instead_of_report_order(self):

        rated = {
            1: set(),
            2: set(),
        }

        future = {
            1: {10},
            2: {20},
        }

        catalog = {
            10: 1,
            20: 1,
        }

        first = evaluate_recommendations(
            recommendations_by_user={
                1: [10],
                2: [10],
            },
            rated_movies_by_user=rated,
            validation_high_rated_movies_by_user=future,
            movie_popularity=catalog,
            K=1,
        )

        second = evaluate_recommendations(
            recommendations_by_user={
                2: [10],
                1: [10],
            },
            rated_movies_by_user=rated,
            validation_high_rated_movies_by_user=future,
            movie_popularity=catalog,
            K=1,
        )

        metric = paired_intervals(
            first,
            second,
        )["ndcg"]

        if metric is None:
            self.fail("Ожидался парный NDCG")

        self.assertEqual(
            metric["interval_95"],
            [0, 0],
        )

    def test_no_targets_or_single_pair(self):

        report = evaluate_recommendations(
            recommendations_by_user={1: [10]},
            rated_movies_by_user={1: set()},
            validation_high_rated_movies_by_user={1: set()},
            movie_popularity={10: 1},
            K=1,
        )

        self.assertIsNone(
            paired_intervals(
                report,
                report,
            )["ndcg"]
        )

        one = evaluate_recommendations(
            recommendations_by_user={1: [10]},
            rated_movies_by_user={1: set()},
            validation_high_rated_movies_by_user={1: {10}},
            movie_popularity={10: 1},
            K=1,
        )

        metric = paired_intervals(
            one,
            one,
        )["ndcg"]

        if metric is None:
            self.fail("У единственной пары есть средняя разница")

        self.assertIsNone(metric["interval_95"])

        with self.assertRaises(ValueError):
            paired_intervals(
                one,
                evaluate_recommendations(
                    recommendations_by_user={},
                    rated_movies_by_user={},
                    validation_high_rated_movies_by_user={},
                    movie_popularity={},
                    K=1,
                ),
            )

        one["users"][1]["ndcg"] = None

        with self.assertRaises(ValueError):
            paired_intervals(
                one,
                one,
            )

        with self.assertRaises(ValueError):
            paired_intervals(
                one,
                report,
            )

    def test_separate_run(self):

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()

            (root / "data/ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,10,5,99\n2,20,3,99\n1,20,4,1577836800\n",
                encoding="utf-8",
            )

            with (
                patch.object(
                    compare_short_history,
                    "ROOT",
                    root,
                ),
                patch("builtins.print"),
            ):
                compare_short_history.main()

            (output,) = (root / "results/short_history").glob("*.json")
            data = json.loads(output.read_text(encoding="utf-8"))

            self.assertFalse((root / "results/knn").exists())

            self.assertEqual(
                data["paired_bootstrap"]["users_count"],
                1,
            )

            self.assertEqual(
                set(data["test"]["models"]),
                {"popularity", "5"},
            )
