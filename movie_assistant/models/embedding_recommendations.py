"""косинусное сходство профиля зрителя с векторами описаний фильмов"""

import numpy as np
from numpy.typing import NDArray


def build_embedding_profile(
        high_rated_tmdb_ids: set[int],
        vectors_by_movie: dict[int, NDArray[np.float64]]
) -> NDArray[np.float64] | None:

    total = None

    for tmdb_id in high_rated_tmdb_ids:
        vector = vectors_by_movie.get(tmdb_id)

        if vector is not None:
            if total is None:
                total = vector.copy()
            else:
                total += vector

    if total is None:
        return None

    norm = np.linalg.norm(total)

    return total / norm if norm else None


def score_embedding_candidates(
        profile: NDArray[np.float64] | None,
        rated_tmdb_ids: set[int],
        vectors_by_movie: dict[int, NDArray[np.float64]]
) -> dict[int, float]:

    if profile is None:
        return {}

    return {
        tmdb_id: float(profile @ vector)
        for tmdb_id, vector in vectors_by_movie.items()
        if tmdb_id not in rated_tmdb_ids
    }
