import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from checks.check_knn_experiment import RATINGS
from movie_assistant.evaluation.comparison import compare_period
from movie_assistant.datasets.data import (
    VALIDATION_START,
    TEST_START,
)
from scripts import compare_knn


class CompareKnnTests(TestCase):
    def test_save_results(self):

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()

            (root / "data/ratings.csv").write_text(
                RATINGS,
                encoding="utf-8",
            )

            with (
                patch.object(
                    compare_knn,
                    "ROOT",
                    root,
                ),
                patch("builtins.print"),
            ):
                compare_knn.main()
                compare_knn.main()

            paths = list((root / "results/knn").glob("*.json"))

            self.assertEqual(
                len(paths),
                2,
            )

            result = json.loads(paths[0].read_text(encoding="utf-8"))

        validation = result["validation"]
        test = result["test"]

        self.assertEqual(
            set(validation["models"]),
            {"popularity", "5", "20", "50"},
        )

        self.assertEqual(
            set(test["models"]),
            {"popularity", str(result["best_k"])},
        )

        for period in (validation, test):
            for key, changes in period["ndcg_changes"].items():
                group = period["models"][key]["all"]

                self.assertEqual(
                    sum(changes.values()),
                    group["evaluated_users_count"],
                )

                self.assertLessEqual(
                    period["users_with_hits"][key],
                    group["total_hits_count"],
                )

                self.assertNotIn(
                    "users",
                    period["models"][key],
                )

    def test_reject_test_with_extra_model(self):

        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "ratings.csv"

            path.write_text(
                RATINGS,
                encoding="utf-8",
            )

            both = compare_period(
                str(path),
                user_ids={7, 9},
                k_values=(1, 2),
                K=4,
                history_end=VALIDATION_START,
                evaluation_end=TEST_START,
            )

            winner = compare_knn.select_best_k(both["knn_by_k"])

            if winner is None:
                self.fail("Для пользователя 7 есть цели")

            with self.assertRaises(ValueError):
                compare_knn.save_results(
                    both,
                    both,
                    winner,
                    root / "output",
                )

            self.assertFalse((root / "output").exists())

    def test_lower_ndcg_is_counted_as_worse(self):

        with TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.csv"

            path.write_text(
                RATINGS.replace(
                    "7,60,5.0,",
                    "7,50,5.0,",
                ),
                encoding="utf-8",
            )

            comparison = compare_period(
                str(path),
                user_ids={7},
                k_values=(2,),
                K=4,
                history_end=VALIDATION_START,
                evaluation_end=TEST_START,
            )

            changes = compare_knn.summarize_period(comparison)["ndcg_changes"][
                "2"
            ]

            self.assertEqual(
                changes,
                {
                    "better": 0,
                    "same": 0,
                    "worse": 1,
                },
            )

    def test_missing_validation_targets(self):

        comparison = compare_period(
            "missing.csv",
            user_ids=set(),
            k_values=(5,),
            K=5,
            history_end=VALIDATION_START,
            evaluation_end=TEST_START,
        )

        with patch.object(
            compare_knn,
            "compare_period",
            return_value=comparison,
        ) as run:
            with patch("builtins.print"), self.assertRaises(ValueError):
                compare_knn.main()

            run.assert_called_once()
