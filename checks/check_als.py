from unittest import TestCase

import numpy as np
from scipy.sparse import csr_matrix

from movie_assistant.models.als import fit_als


def reference_update(
        interactions: np.ndarray,
        fixed: np.ndarray,
        regularization: float,
        alpha: float
) -> np.ndarray:

    result = np.zeros((interactions.shape[0], fixed.shape[1]))
    gram = fixed.T @ fixed

    for row_index, row in enumerate(interactions):
        observed = np.flatnonzero(row)
        selected = fixed[observed]

        matrix = gram + alpha * selected.T @ selected
        matrix += regularization * np.eye(fixed.shape[1])

        result[row_index] = np.linalg.solve(
            matrix,
            (1 + alpha) * selected.sum(axis=0),
        )

    return result


class AlsTests(TestCase):
    def test_matches_independent_dense_reference(self):

        values = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
            ],
            dtype=float,
        )

        users, items = fit_als(
            csr_matrix(values),
            factors=3,
            iterations=2,
            regularization=0.3,
            alpha=4.0,
            seed=7,
        )

        rng = np.random.default_rng(7)

        expected_users = rng.normal(
            0,
            1 / np.sqrt(3),
            (3, 3),
        )

        expected_items = rng.normal(
            0,
            1 / np.sqrt(3),
            (4, 3),
        )

        for _ in range(2):
            expected_users = reference_update(
                values,
                expected_items,
                0.3,
                4.0,
            )

            expected_items = reference_update(
                values.T,
                expected_users,
                0.3,
                4.0,
            )

        np.testing.assert_allclose(
            users,
            expected_users,
            rtol=1e-12,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            items,
            expected_items,
            rtol=1e-12,
            atol=1e-12,
        )

        np.testing.assert_array_equal(
            users[2],
            np.zeros(3),
        )

    def test_nonzero_means_binary_and_input_is_unchanged(self):

        matrix = csr_matrix(
            ([2.0, 5.0, -3.0], ([0, 0, 1], [1, 1, 0])),
            shape=(3, 3),
        )

        before = matrix.copy()

        actual = fit_als(
            matrix,
            factors=2,
            iterations=1,
        )

        binary = csr_matrix(
            ([1.0, 1.0], ([0, 1], [1, 0])),
            shape=(3, 3),
        )

        expected = fit_als(
            binary,
            factors=2,
            iterations=1,
        )

        for left, right in zip(
            actual,
            expected,
        ):
            np.testing.assert_allclose(
                left,
                right,
            )

        np.testing.assert_array_equal(
            matrix.toarray(),
            before.toarray(),
        )

    def test_reproducibility_and_zero_alpha(self):

        matrix = csr_matrix(
            [
                [1, 0],
                [0, 1],
            ]
        )

        first = fit_als(
            matrix,
            factors=2,
            iterations=2,
            alpha=0,
        )

        second = fit_als(
            matrix,
            factors=2,
            iterations=2,
            alpha=0,
        )

        for left, right in zip(
            first,
            second,
        ):
            np.testing.assert_array_equal(
                left,
                right,
            )

    def test_invalid_inputs(self):

        with self.assertRaises(TypeError):
            fit_als(np.eye(2))  # type: ignore[arg-type]

        for kwargs in (
            {"factors": 0},
            {"iterations": 0},
            {"regularization": 0},
            {"alpha": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_als(
                    csr_matrix((1, 1)),
                    **kwargs,
                )
