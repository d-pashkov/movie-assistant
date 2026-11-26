from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from checks.check_knn_experiment import RATINGS
from movie_assistant.evaluation.comparison import (
    compare_period,
    select_best_k,
)
from movie_assistant.datasets.data import (
    TEST_START,
    VALIDATION_START,
)


class RankingTimeTests(TestCase):
    def test_future_target_changes_selection_but_not_rankings(self):

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "ratings.csv"

        for target, winner in ((60, 2), (50, 1)):
            with self.subTest(target=target):
                rows = RATINGS.replace(
                    "7,60,5.0,1546300800",
                    f"7,{target},5.0,1546300800",
                )

                path.write_text(
                    rows,
                    encoding="utf-8",
                )

                result = compare_period(
                    str(path),
                    user_ids={7, 9},
                    k_values=(1, 2),
                    K=4,
                    batch_size=2,
                    history_end=VALIDATION_START,
                    evaluation_end=TEST_START,
                )

                models = result["knn_by_k"]

                for model, expected in (
                    (result["popularity"], [50, 70, 40, 60]),
                    (models[1], [50, 40, 70, 60]),
                    (models[2], [40, 50, 60, 70]),
                ):
                    users = model["report"]["users"]

                    self.assertEqual(
                        users[7]["recommendations"],
                        expected,
                    )

                    self.assertEqual(
                        users[9]["recommendations"],
                        [20, 10, 30, 50],
                    )

                    self.assertIsNone(users[9]["ndcg"])

                self.assertEqual(
                    select_best_k(models),
                    winner,
                )

                expected_ndcg = 0.5 if target == 60 else 1.0

                self.assertEqual(
                    models[winner]["report"]["mean_ndcg"],
                    expected_ndcg,
                )
