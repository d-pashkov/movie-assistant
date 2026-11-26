from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from checks.check_knn_experiment import RATINGS
from movie_assistant.evaluation.comparison import (
    compare_period,
    select_best_k,
    summarize_model,
)
from movie_assistant.datasets.data import (
    VALIDATION_START,
    TEST_START,
)
from movie_assistant.evaluation.experiments import (
    evaluate_recommendations,
)


class ComparisonTests(TestCase):
    def setUp(self):

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "ratings.csv")

        Path(self.path).write_text(
            RATINGS,
            encoding="utf-8",
        )

    def test_group_boundaries_and_means(self):

        report = evaluate_recommendations(
            recommendations_by_user={
                1: [10],
                2: [20, 30],
                3: [],
                4: [20],
            },
            rated_movies_by_user={
                1: set(),
                2: set(),
                3: set(),
                4: set(),
            },
            validation_high_rated_movies_by_user={
                1: {10},
                2: {10, 20, 40, 50},
                3: set(),
                4: {10},
            },
            movie_popularity={
                10: 1,
                20: 1,
                30: 1,
                40: 1,
                50: 1,
            },
            K=2,
        )

        liked = {
            1: 1,
            2: 5,
            3: 0,
            4: 6,
        }

        personal = {
            1: 1,
            2: 1,
            3: 0,
            4: 0,
        }

        original = deepcopy((report, liked, personal))

        model = summarize_model(
            report=report,
            liked_counts_by_user=liked,
            personal_counts_by_user=personal,
            K=2,
        )

        self.assertEqual(
            (report, liked, personal),
            original,
        )

        self.assertIs(
            model["report"],
            report,
        )

        groups = model["groups"]

        self.assertEqual(
            groups["short"]["mean_recall"],
            0.625,
        )

        self.assertEqual(
            groups["short"]["personal_rate"],
            0.5,
        )

        self.assertEqual(
            groups["short"]["fill_rate"],
            0.75,
        )

        self.assertEqual(
            groups["long"]["mean_ndcg"],
            0.0,
        )

        self.assertIsNone(groups["cold"]["mean_recall"])

        self.assertEqual(
            groups["cold"]["fill_rate"],
            0.0,
        )

        self.assertEqual(
            groups["all"]["evaluated_users_count"],
            3,
        )

        self.assertEqual(
            groups["all"]["mean_recall"],
            1.25 / 3,
        )

        self.assertEqual(
            groups["all"]["total_hits_count"],
            2,
        )

        self.assertEqual(
            groups["all"]["fill_rate"],
            0.5,
        )

        self.assertEqual(
            groups["all"]["personal_rate"],
            0.25,
        )

    def test_empty_users(self):

        result = compare_period(
            "missing.csv",
            user_ids=set(),
            k_values=(5, 20),
            K=5,
            history_end=VALIDATION_START,
            evaluation_end=TEST_START,
        )

        self.assertIsNone(select_best_k(result["knn_by_k"]))

        for model in [
            result["popularity"],
            *result["knn_by_k"].values(),
        ]:
            self.assertEqual(
                model["report"]["users"],
                {},
            )

            self.assertEqual(
                set(model["groups"]),
                {"all", "cold", "short", "long"},
            )

            for row in model["groups"].values():
                self.assertEqual(
                    row["users_count"],
                    0,
                )

                self.assertIsNone(row["personal_rate"])
                self.assertIsNone(row["fill_rate"])
                self.assertIsNone(row["mean_ndcg"])
                self.assertIsNone(row["mean_recall"])

    def test_selection(self):

        models = compare_period(
            "",
            user_ids=set(),
            k_values=(50, 20, 5),
            K=5,
            history_end=1,
            evaluation_end=2,
        )["knn_by_k"]

        self.assertIsNone(select_best_k({}))

        models[20]["report"]["mean_ndcg"] = 0.0
        models[5]["report"]["mean_ndcg"] = 0.0

        self.assertEqual(
            select_best_k(models),
            5,
        )

        models[20]["report"]["mean_ndcg"] = 1e-12

        original = deepcopy(models)

        self.assertEqual(
            select_best_k(models),
            20,
        )

        self.assertEqual(
            models,
            original,
        )

    def test_invalid_parameters(self):

        for values, K, size, end in (
            ((), 5, 2, 3),
            ((1, 1), 5, 2, 3),
            ((0,), 5, 2, 3),
            ((1,), 0, 2, 3),
            ((1,), 5, 0, 3),
            ((1,), 5, 2, 2),
        ):
            with self.assertRaises(ValueError):
                compare_period(
                    "",
                    user_ids={7},
                    k_values=values,
                    K=K,
                    batch_size=size,
                    history_end=2,
                    evaluation_end=end,
                )
