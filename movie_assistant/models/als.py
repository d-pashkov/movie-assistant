"""обучение ALS по высоким оценкам зрителей без учёта повторов"""

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import (
    csr_matrix,
    issparse,
)


def _update_factors(
        interactions: csr_matrix,
        fixed: NDArray[np.float64],
        regularization: float,
        alpha: float,
        batch_size: int = 1024
) -> NDArray[np.float64]:

    row_count = len(interactions.indptr) - 1
    factors = fixed.shape[1]

    updated = np.zeros(
        (row_count, factors),
        dtype=np.float64,
    )

    gram = fixed.T @ fixed
    base = gram + regularization * np.eye(factors)

    for batch_start in range(0, row_count, batch_size):
        batch_end = min(batch_start + batch_size, row_count)

        matrices = np.broadcast_to(
            base,
            (batch_end - batch_start, factors, factors),
        ).copy()

        right_sides = np.zeros(
            (batch_end - batch_start, factors),
            dtype=np.float64,
        )

        for offset, row in enumerate(range(batch_start, batch_end)):
            start, end = interactions.indptr[row : row + 2]
            indices = interactions.indices[start:end]

            if indices.size:
                observed = fixed[indices]
                matrices[offset] += alpha * (observed.T @ observed)
                right_sides[offset] = (1.0 + alpha) * observed.sum(axis=0)

        updated[batch_start:batch_end] = np.linalg.solve(
            matrices,
            right_sides[..., None],
        )[..., 0]

    return updated


def fit_als(
        interactions: csr_matrix,
        factors: int = 12,
        iterations: int = 4,
        regularization: float = 0.1,
        alpha: float = 10.0,
        seed: int = 42
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """после суммирования дублей любая ненулевая связь получает вес 1"""

    if not issparse(interactions) or interactions.ndim != 2:
        raise TypeError("interactions must be a sparse matrix")

    if not isinstance(factors, int) or factors < 1:
        raise ValueError("factors must be a positive integer")

    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")

    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")

    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")

    matrix = csr_matrix(
        interactions,
        dtype=np.float64,
        copy=True,
    )

    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.data[:] = 1.0
    matrix.sort_indices()

    transposed = matrix.T.tocsr()

    rng = np.random.default_rng(seed)

    user_factors = rng.normal(
        0.0,
        1.0 / np.sqrt(factors),
        (len(matrix.indptr) - 1, factors),
    )

    item_factors = rng.normal(
        0.0,
        1.0 / np.sqrt(factors),
        (len(transposed.indptr) - 1, factors),
    )

    for _ in range(iterations):
        user_factors = _update_factors(
            matrix,
            item_factors,
            regularization,
            alpha,
        )

        item_factors = _update_factors(
            transposed,
            user_factors,
            regularization,
            alpha,
        )

    return user_factors, item_factors
