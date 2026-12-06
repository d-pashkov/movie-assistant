"""проверка выборки зрителей и результатов подбора параметров CatBoost"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from catboost import CatBoostRanker
import numpy as np
import pandas as pd

from movie_assistant.datasets.ranking import Window
from movie_assistant.evaluation import ml_experiments
from movie_assistant.models.hybrid import Ranking
from scripts import ml_experiments as ml_experiment_script


FEATURES = ml_experiments.FEATURES


def make_window(
        year: int,
        users: int = 3
) -> Window:

    rows = []
    targets = {}
    liked_counts = {}
    generation_ms = []

    for uid in range(1, users + 1):
        target = 100 + uid
        targets[uid] = {target}

        liked_counts[uid] = uid * 2
        generation_ms.append(float(uid))

        for mid, label in ((target, 1.0), (200 + uid, 0.0), (300 + uid, 0.0)):
            row: dict[str, int | float] = {
                "uid": uid,
                "mid": mid,
            }

            row.update(
                {
                    feature: float(
                        label if feature == FEATURES[0] else mid % 7
                    )
                    for feature in FEATURES
                }
            )

            rows.append(row)

    # цель 999 увеличивает знаменатель NDCG, хотя её нет среди кандидатов
    if users >= 3:
        targets[users].add(999)

    return Window(
        year=year,
        candidates=pd.DataFrame(rows),
        targets=targets,
        liked_counts=liked_counts,
        catalog=Ranking(
            list(range(1, 1000)),
            np.ones(
                999,
                dtype=np.int64,
            ),
        ),
        generation_ms=generation_ms,
        preparation_s=1.25,
    )


class MlExperimentsTests(TestCase):
    def test_subset_preserves_whole_groups_and_parent(self):

        window = make_window(2018)
        original = window.candidates.copy(deep=True)

        selected = ml_experiments.subset(
            window,
            [3, 1],
        )

        self.assertEqual(
            selected.year,
            2018,
        )

        self.assertEqual(
            selected.targets,
            {
                1: {101},
                3: {103, 999},
            },
        )

        self.assertEqual(
            selected.liked_counts,
            {
                1: 2,
                3: 6,
            },
        )

        self.assertEqual(
            selected.generation_ms,
            [1.0, 3.0],
        )

        self.assertEqual(
            selected.preparation_s,
            window.preparation_s,
        )

        self.assertIs(
            selected.catalog,
            window.catalog,
        )

        self.assertEqual(
            selected.candidates.uid.unique().tolist(),
            [1, 3],
        )

        self.assertEqual(
            selected.candidates.groupby("uid").size().to_dict(),
            {
                1: 3,
                3: 3,
            },
        )

        selected.candidates.loc[:, "mid"] = -1

        pd.testing.assert_frame_equal(
            window.candidates,
            original,
        )

    def test_subset_keeps_whole_groups_on_larger_window(self):

        window = make_window(
            2018,
            users=120,
        )

        users = list(range(113, 1, -3))

        selected = ml_experiments.subset(
            window,
            users,
        )

        self.assertEqual(
            len(selected.targets),
            len(users),
        )

        self.assertEqual(
            len(selected.candidates),
            3 * len(users),
        )

        self.assertEqual(
            set(selected.candidates.uid.unique()),
            set(users),
        )

        self.assertTrue(all(selected.candidates.groupby("uid").size() == 3))

        self.assertEqual(
            selected.generation_ms,
            [
                float(uid)
                for uid in selected.liked_counts
            ],
        )

    def test_subset_rejects_empty_duplicate_and_unknown_users(self):

        window = make_window(2018)

        for users in ([], [1, 1], [4]):
            with self.subTest(users=users), self.assertRaises(ValueError):
                ml_experiments.subset(
                    window,
                    users,
                )

    def test_study_report_on_tiny_windows(self):

        train = make_window(2018)
        validation = make_window(2019)

        report = ml_experiments.run_study(
            train,
            validation,
        )

        self.assertEqual(
            report["seed"],
            42,
        )

        self.assertEqual(
            report["train_year"],
            2018,
        )

        self.assertEqual(
            report["validation_year"],
            2019,
        )

        self.assertEqual(
            report["train"]["users"],
            3,
        )

        self.assertEqual(
            report["validation"]["with_targets"],
            3,
        )

        self.assertEqual(
            report["validation"]["targets"],
            4,
        )

        self.assertEqual(
            {
                name: len(trials)
                for name, trials in report["search"].items()
            },
            {
                "grid": 18,
                "random": 18,
                "optuna": 18,
            },
        )

        grid = {
            (depth, rate, penalty)
            for depth in ml_experiments.DEPTHS[::2]
            for rate in ml_experiments.RATES[::2]
            for penalty in ml_experiments.PENALTIES[::4]
        }

        grid_trials = report["search"]["grid"]
        random_trials = report["search"]["random"]

        grid_settings = {
            (t["depth"], t["learning_rate"], t["l2_leaf_reg"])
            for t in grid_trials
        }

        random_settings = [
            (t["depth"], t["learning_rate"], t["l2_leaf_reg"])
            for t in random_trials
        ]

        self.assertEqual(
            grid_settings,
            grid,
        )

        self.assertEqual(
            len(grid_trials),
            len(grid_settings),
        )

        self.assertEqual(
            len(random_settings),
            len(set(random_settings)),
        )

        self.assertTrue(
            set(random_settings)
            <= set(
                (d, r, p)
                for d in ml_experiments.DEPTHS
                for r in ml_experiments.RATES
                for p in ml_experiments.PENALTIES
            )
        )

        trials = [
            trial
            for group in report["search"].values()
            for trial in group
        ]

        self.assertEqual(
            report["selected"]["ndcg"],
            max(t["ndcg"] for t in trials),
        )

        self.assertEqual(
            len(report["learning_curve"]),
            1,
        )

        self.assertEqual(
            report["learning_curve"][0]["users"],
            3,
        )

        self.assertEqual(
            report["learning_curve"][0]["with_targets"],
            3,
        )

        self.assertEqual(
            report["learning_curve"][0]["pair_users"],
            3,
        )

        self.assertAlmostEqual(
            report["learning_curve"][0]["validation_ndcg"],
            report["selected"]["ndcg"],
            places=10,
        )

        checkpoints = {1, report["selected"]["trees"], *range(10, 301, 10)}

        self.assertEqual(
            [
                p["trees"]
                for p in report["tree_curve"]
            ],
            sorted(checkpoints),
        )

        selected_checkpoint = next(
            point
            for point in report["tree_curve"]
            if point["trees"] == report["selected"]["trees"]
        )

        self.assertAlmostEqual(
            selected_checkpoint["validation_ndcg"],
            report["selected"]["ndcg"],
            places=10,
        )

    def test_ndcg_denominator_includes_target_missing_from_candidates(self):

        window = make_window(2019)

        model = CatBoostRanker()

        scores = np.tile(
            [1.0, 0.0, 0.0],
            3,
        )

        expected = (1.0 + 1.0 + 1.0 / (1.0 + 1.0 / np.log2(3))) / 3

        with patch.object(
            model,
            "predict",
            return_value=scores,
        ):
            self.assertAlmostEqual(
                ml_experiments._score(
                    model,
                    window,
                ),
                expected,
            )

    def test_study_rejects_nonchronological_windows(self):

        with self.assertRaises(ValueError):
            ml_experiments.run_study(
                make_window(2019),
                make_window(2019),
            )

    def test_script_builds_the_two_year_windows_and_writes_json(self):

        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results"

            expected = {
                "seed": 42,
                "selected": {"ndcg": 0.5},
            }

            with (
                patch.object(
                    ml_experiment_script,
                    "load_ratings",
                ) as load,
                patch.object(
                    ml_experiment_script,
                    "build_window",
                    side_effect=lambda db, folder, year, sample: make_window(
                        year
                    ),
                ) as build,
                patch.object(
                    ml_experiment_script,
                    "run_study",
                    return_value=expected,
                ) as study,
            ):
                result = ml_experiment_script.run(
                    root,
                    output,
                )

            self.assertEqual(
                result,
                expected,
            )

            load.assert_called_once()

            self.assertEqual(
                [
                    (call.kwargs["year"], call.kwargs["sample"])
                    for call in build.call_args_list
                ],
                [(2018, 1200), (2019, 600)],
            )

            study.assert_called_once()

            self.assertEqual(
                json.loads(
                    (output / "summary.json").read_text(encoding="utf-8")
                ),
                expected,
            )
