"""проверка отбора соседей на граничных случаях"""

from unittest import TestCase

import numpy as np
from scipy.sparse import csr_matrix

from movie_assistant.datasets.ranking import (
    _top_neighbors,
    knn_scores,
)


class NeighborTests(TestCase):
    def test_partition_matches_full_sort_on_ties(self) -> None:

        rng = np.random.default_rng(42)

        for size in (0, 1, 4, 5, 6, 250, 10_000):
            ids = rng.permutation(size)

            for values in (
                rng.integers(
                    0,
                    4,
                    size=size,
                )
                / 4,
                np.ones(size),
                rng.random(size),
            ):
                expected = sorted(
                    zip(
                        ids.tolist(),
                        values.tolist(),
                    ),
                    key=lambda pair: (-pair[1], pair[0]),
                )

                for k in (1, 5, 10, size + 1):
                    self.assertEqual(
                        _top_neighbors(
                            ids,
                            values,
                            k,
                        ),
                        expected[:k],
                    )

    def test_block_before_top_k_and_sum(self) -> None:

        audience = csr_matrix(np.ones((9, 1)))
        viewers = audience.T.tocsr()

        # при равных баллах исключаем оба исходных фильма и два наименьших ID
        self.assertEqual(
            knn_scores(
                audience,
                viewers,
                sources=[3, 5],
                blocked={0, 1, 3, 5},
                k=3,
            ),
            {
                2: 2.0,
                4: 2.0,
                6: 2.0,
            },
        )

        self.assertEqual(
            knn_scores(
                audience,
                viewers,
                sources=[3],
                blocked=set(range(9)),
            ),
            {},
        )

        self.assertEqual(
            knn_scores(
                audience,
                viewers,
                sources=[],
                blocked=set(),
            ),
            {},
        )

        with self.assertRaises(ValueError):
            knn_scores(
                audience,
                viewers,
                sources=[3],
                blocked=set(),
                k=0,
            )
