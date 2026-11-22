"""ручная сверка ошибок и прогнозов высокой оценки"""

from unittest import TestCase

import numpy as np
from sklearn.metrics import (
    auc,
    precision_recall_curve,
)

from movie_assistant import ROOT
from scripts.rating_diagnostics import (
    classification_metrics,
    diagnose_ratings,
)


class DiagnosticTests(TestCase):
    def test_weighted_scores_match_events(self):

        row = classification_metrics(
            np.array([0.0, 0.5, 1.0]),
            np.array([1, 1, 2]),
            np.array([3, 2, 2]),
        )

        self.assertEqual(
            row["confusion"],
            {
                "tn": 2,

                "fp": 1,

                "fn": 1,

                "tp": 3,
            },
        )

        self.assertEqual(
            row["precision"],
            3 / 4,
        )

        self.assertEqual(
            row["recall"],
            3 / 4,
        )

        # 4 положительные строки образуют 12 пар с тремя отрицательными.
        self.assertAlmostEqual(
            row["roc_auc"],
            (1 + 2.5 + 6) / 12,
        )

        p, r, _ = precision_recall_curve(
            [1, 0, 0, 1, 0, 1, 1],
            [0, 0, 0, 0.5, 0.5, 1, 1],
        )

        self.assertAlmostEqual(
            row["pr_auc"],
            auc(
                r,
                p,
            ),
        )

        self.assertEqual(
            row["calibration"][-1]["bin"],
            9,
        )

        self.assertEqual(
            row["calibration"][0]["observed"],
            1 / 3,
        )

    def test_single_class_and_invalid_counts(self):

        row = classification_metrics(
            np.array([0.2]),
            np.array([0]),
            np.array([2]),
        )

        for key in ("roc_auc", "pr_auc", "precision", "recall"):
            self.assertIsNone(row[key])

        with self.assertRaises(ValueError):
            classification_metrics(
                np.array([0.6]),
                np.array([2]),
                np.array([1]),
            )

    def test_mae_includes_new_movie(self):

        path = str(ROOT / "examples/ratings.csv")

        result = diagnose_ratings(
            path,
            batch_size=2,
        )

        # До начала теста восемь оценок с суммой 31.5. Для 40 истории нет.
        mean = 31.5 / 8

        self.assertEqual(
            result["ratings"],
            3,
        )

        self.assertAlmostEqual(
            result["global_mae"],
            (4.5 - mean + mean - 2 + 5 - mean) / 3,
        )

        self.assertAlmostEqual(
            result["movie_mae"],
            (abs(4.5 - 14 / 3) + 1 + 5 - mean) / 3,
        )

        self.assertEqual(
            result,
            diagnose_ratings(
                path,
                batch_size=50,
            ),
        )
