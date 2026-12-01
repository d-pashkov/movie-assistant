"""порядок фильмов общий для обеих моделей, а NaN означает пропуск балла"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from movie_assistant.datasets.content_data import ContentIndex

Scores = NDArray[np.float64]
Rule = Literal["mean", "maximin"]


def content_matrix(
        ids: list[int],
        index: ContentIndex
) -> csr_matrix:

    columns = {
        feature: i
        for i, feature in enumerate(index.movies_by_feature)
    }

    weights = []
    features = []
    offsets = [0]

    for key in ids:
        for feature, weight in index.vectors_by_movie[key].items():
            features.append(columns[feature])
            weights.append(weight)

        offsets.append(len(weights))

    return csr_matrix(
        (weights, features, offsets),
        shape=(len(ids), len(columns)),
        dtype=float,
    )


def audience_matrix(
        rows: NDArray[np.int64],
        viewers: NDArray[np.int64],
        size: int
) -> csr_matrix:

    # повторные высокие оценки одного фильма одним зрителем дают одну связь
    _, columns = np.unique(
        viewers,
        return_inverse=True,
    )

    matrix = csr_matrix(
        (np.ones(rows.size), (rows, columns)),
        shape=(size, int(columns.max(initial=-1)) + 1),
    )

    counts = np.diff(matrix.indptr)

    matrix.data[:] = np.repeat(
        1
        / np.sqrt(
            np.maximum(
                counts,
                1,
            )
        ),
        counts,
    )

    return matrix


def similarities(
        matrix: csr_matrix,
        liked_rows: list[int]
) -> Scores:

    scores = np.full(
        len(matrix.indptr) - 1,
        np.nan,
    )

    if liked_rows:
        profile = np.asarray(matrix[liked_rows].sum(axis=0)).ravel()
        norm = np.linalg.norm(profile)

        if norm:
            scores = np.asarray(matrix @ (profile / norm)).ravel()
            scores[np.diff(matrix.indptr) == 0] = np.nan

    return scores


def available_mean(
        scores: Scores
) -> float | None:

    valid = np.isfinite(scores)

    return float(scores[valid].mean()) if valid.any() else None


def blend(
        content: Scores,
        other: Scores,
        weight: float
) -> Scores:

    if not 0 <= weight <= 1 or content.shape != other.shape:
        raise ValueError("Нужны одинаковые каталоги и вес от 0 до 1")

    if weight == 0:
        return other.copy()

    if weight == 1:
        return content.copy()

    left, right = available_mean(content), available_mean(other)

    if left is None:
        return other.copy()

    if right is None:
        return content.copy()

    # подставляем средний балл источника, чтобы не менять вес второго
    result = weight * np.where(
        np.isfinite(content),
        content,
        left,
    ) + (1 - weight) * np.where(
        np.isfinite(other),
        other,
        right,
    )

    result[~(np.isfinite(content) | np.isfinite(other))] = np.nan

    return result


def group_scores(
        members: list[Scores],
        rule: Rule
) -> Scores:

    if not members or rule not in ("mean", "maximin"):
        raise ValueError("Нужны участники и способ выбора")

    if rule == "maximin":
        return np.fmin.reduce(members)

    # сортируем, чтобы порядок зрителей не влиял на округление суммы
    values = np.sort(
        np.stack(members),
        axis=0,
    )

    count = np.isfinite(values).sum(axis=0)

    return np.divide(
        np.nansum(
            values,
            axis=0,
        ),
        count,
        out=np.full(
            count.shape,
            np.nan,
        ),
        where=count > 0,
    )


@dataclass
class Ranking:
    ids: list[int]
    popularity: NDArray[np.int64]

    def __post_init__(self) -> None:

        if (
            len(self.ids) != len(self.popularity) or
            self.ids != sorted(set(self.ids))
        ):
            raise ValueError("Нужны уникальные ID по возрастанию и их частоты")

        self.positions = {
            key: i
            for i, key in enumerate(self.ids)
        }

        self.order = np.argsort(
            -self.popularity,
            kind="stable",
        )

    def top(
            self,
            scores: Scores,
            blocked: set[int],
            limit: int = 5
    ) -> list[int]:

        if limit <= 0 or scores.shape != self.popularity.shape:
            raise ValueError("Нужны положительный лимит и один балл на фильм")

        # при равенстве выше фильм с большим числом оценок, затем с меньшим ID
        values = scores[self.order]
        values[~np.isfinite(values)] = -np.inf

        allowed = np.ones(
            len(self.ids),
            dtype=bool,
        )

        allowed[
            [
                self.positions[key]
                for key in blocked
                if key in self.positions
            ]
        ] = False

        candidates = np.flatnonzero(allowed[self.order])

        if len(candidates) > limit:
            available = values[candidates]

            boundary = np.partition(
                available,
                -limit,
            )[-limit]

            better = candidates[available > boundary]
            tied = candidates[available == boundary][: limit - len(better)]
            candidates = np.concatenate((better, tied))

        chosen = candidates[
            np.argsort(
                -values[candidates],
                kind="stable",
            )
        ]

        return [
            self.ids[i]
            for i in self.order[chosen]
        ]
