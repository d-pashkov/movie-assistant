"""ручная сверка метрик списков и прогнозов высокой оценки"""

import json
from contextlib import redirect_stdout
from io import StringIO
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from sklearn.metrics import (
    auc,
    precision_recall_curve,
)

from checks.check_ml_experiments import make_window
from movie_assistant import ROOT
from movie_assistant.evaluation.experiments import evaluate_recommendations
from movie_assistant.evaluation.list_metrics import list_metrics
from movie_assistant.models.hybrid import Ranking
from movie_assistant.models.reranking import (
    FEATURES,
    RankerScorer,
    fit_model,
)
from scripts.compare_rankers import run
from scripts.rating_diagnostics import (
    classification_metrics,
    diagnose_ratings,
)


class DiagnosticTests(TestCase):
    def test_short_lists_and_unknown_genres(self):

        window = make_window(2022)

        window.catalog = Ranking(
            [1, 2, 3],
            np.array([3, 0, 2]),
        )

        window.targets = {
            1: {2, 3},
            2: {1},
            3: set(),
        }

        report = evaluate_recommendations(
            {
                1: [1, 2, 3],
                2: [],
                3: [2],
            },
            {
                1: set(),
                2: set(),
                3: set(),
            },
            window.targets,
            {
                1: 3,
                2: 0,
                3: 2,
            },
            K=5,
        )

        row = list_metrics(
            window,
            report,
            {
                1: {"A", "B"},
                2: {"B"},
                3: set(),
            },
        )

        self.assertEqual(
            row["precision"],
            2 / 10,
        )

        self.assertEqual(
            row["hit_rate"],
            1 / 2,
        )

        self.assertEqual(
            row["mrr"],
            1 / 4,
        )

        self.assertEqual(
            row["diversity"],
            1 / 2,
        )

        self.assertEqual(
            row["with_genre_pairs"],
            1,
        )

        self.assertEqual(
            row["with_recommendations"],
            2,
        )

        assert row["novelty_bits"] is not None

        self.assertAlmostEqual(
            row["novelty_bits"],
            ((1 + 3 + log2(8 / 3)) / 3 + 3) / 2,
        )

    def test_no_targets_or_recommendations(self):

        window = make_window(2022)
        window.targets = {1: set()}

        report = evaluate_recommendations(
            {1: []},
            {1: set()},
            window.targets,
            {},
            K=5,
        )

        row = list_metrics(
            window,
            report,
            {},
        )

        for key in (
            "precision",
            "hit_rate",
            "mrr",
            "novelty_bits",
            "diversity",
        ):
            self.assertIsNone(row[key])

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

    def test_listwise_and_saved_comparison(self):

        model = fit_model(
            "listwise",
            6,
            make_window(2018),
            make_window(2019),
            FEATURES,
        )

        self.assertIsInstance(
            model,
            RankerScorer,
        )

        assert isinstance(model, RankerScorer)

        self.assertEqual(
            model.model.get_all_params()["loss_function"],
            "QuerySoftMax",
        )

        with TemporaryDirectory() as temp:
            folder = Path(temp)

            (folder / "movies.csv").write_text(
                "movieId,title,genres\n101,One,Drama\n"
            )

            windows = [
                make_window(year)
                for year in range(2018, 2023)
            ]

            with (
                redirect_stdout(StringIO()),
                patch("scripts.compare_rankers.load_ratings"),
                patch(
                    "scripts.compare_rankers.build_window",
                    side_effect=windows,
                ),
            ):
                result = run(
                    folder,
                    folder,
                )

            self.assertEqual(
                result,
                json.loads((folder / "summary.json").read_text()),
            )

            self.assertEqual(
                set(result["validation"]),
                {"catboost", "ranker", "listwise"},
            )

            for test in result["tests"].values():
                self.assertEqual(
                    test["methods"]["listwise"]["precision"],
                    1 / 5,
                )

                self.assertEqual(
                    test["methods"]["ranker"]["with_hits"],
                    3,
                )
