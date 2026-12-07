"""проверка опциональной нейросети для reranking"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch  # noqa: F401
except ImportError:
    HAS_TORCH = False
else:
    HAS_TORCH = True

from movie_assistant.datasets.ranking import Window
from movie_assistant.models.hybrid import Ranking
from movie_assistant.models.neural import (
    fit_neural,
    load_neural,
)
from movie_assistant.models.reranking import FEATURES


@unittest.skipUnless(
    HAS_TORCH,
    "для тестов установите дополнение neural",
)
class NeuralChecks(unittest.TestCase):
    @staticmethod
    def _window(
            year: int = 2020
    ) -> Window:

        rows = []

        for uid in (1, 2):
            for mid in range(1, 7):
                row = {
                    feature: float(mid + uid)
                    for feature in FEATURES
                }

                row.update(
                    uid=uid,
                    mid=mid,
                    movie_popularity=mid,
                )

                rows.append(row)

        frame = pd.DataFrame(rows)
        frame.loc[0, FEATURES[0]] = np.nan

        return Window(
            year=year,
            candidates=frame,
            targets={
                1: {1, 2},
                2: {5, 6},
            },
            liked_counts={
                1: 2,
                2: 2,
            },
            catalog=Ranking(
                [],
                np.array(
                    [],
                    dtype=np.int64,
                ),
            ),
            generation_ms=[],
            preparation_s=0.0,
        )

    def test_fit_produces_finite_scores_and_restores_best_epoch(self) -> None:

        window = self._window()
        validation = self._window(2021)

        model = fit_neural(
            window,
            validation,
            max_epochs=3,
            patience=2,
            batch_size=4,
        )

        scores = model.scores(validation.candidates)

        self.assertEqual(
            scores.shape,
            (len(validation.candidates),),
        )

        self.assertTrue(np.isfinite(scores).all())

        self.assertGreaterEqual(
            model.best_epoch,
            1,
        )

        self.assertLessEqual(
            model.best_epoch,
            3,
        )

        self.assertTrue(np.isfinite(model.best_ndcg))

    def test_train_only_scaling_and_early_stopping(self) -> None:

        train = self._window()
        validation = self._window(2021)
        original = train.candidates.copy(deep=True)

        reference = fit_neural(
            train,
            validation,
            max_epochs=1,
        )

        validation.candidates[FEATURES[0]] = 9000.0

        with patch(
            "movie_assistant.models.neural.validation_ndcg",
            side_effect=[0.6, 0.4, 0.3],
        ) as metric:
            model = fit_neural(
                train,
                validation,
                max_epochs=8,
                patience=2,
            )

        self.assertEqual(
            metric.call_count,
            3,
        )

        self.assertEqual(
            model.best_epoch,
            1,
        )

        np.testing.assert_array_equal(
            model.means,
            reference.means,
        )

        np.testing.assert_array_equal(
            model.scales,
            reference.scales,
        )

        np.testing.assert_array_equal(
            model.scores(original),
            reference.scores(original),
        )

        pd.testing.assert_frame_equal(
            train.candidates,
            original,
        )

        with self.assertRaises(ValueError):
            fit_neural(
                train,
                train,
            )

    def test_constant_and_missing_columns(self) -> None:

        train = self._window()
        validation = self._window(2021)

        train.candidates[FEATURES] = train.candidates[FEATURES].astype(
            np.float32
        )

        train.candidates[FEATURES[0]] = np.float32(3)
        train.candidates[FEATURES[1]] = np.float32(np.nan)

        model = fit_neural(
            train,
            validation,
            max_epochs=1,
        )

        np.testing.assert_array_equal(
            model.means[:2],
            [3, 0],
        )

        np.testing.assert_array_equal(
            model.scales[:2],
            [1, 1],
        )

        self.assertTrue(np.isfinite(model.scores(validation.candidates)).all())

    def test_weights_only_roundtrip(self) -> None:

        window = self._window()
        validation = self._window(2021)

        model = fit_neural(
            window,
            validation,
            max_epochs=2,
            patience=2,
        )

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "neural.pt"
            model.save(path)
            loaded = load_neural(path)

        np.testing.assert_allclose(
            model.scores(validation.candidates),
            loaded.scores(validation.candidates),
        )

        self.assertEqual(
            loaded.best_epoch,
            model.best_epoch,
        )

        self.assertEqual(
            loaded.best_ndcg,
            model.best_ndcg,
        )


if __name__ == "__main__":
    unittest.main()
