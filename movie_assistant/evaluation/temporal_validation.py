"""выборка зрителей по истории оценок до даты выдачи"""

from math import sqrt
from random import Random
from typing import NamedTuple

import numpy as np

from movie_assistant.evaluation.comparison import SHORT_HISTORY_LIMIT
from movie_assistant.datasets.data import (
    read_ratings_batches,
    RATING_THRESHOLD,
)
from movie_assistant.schemas import (
    MetricDifference,
    RecommendationExperiment,
)


class HistorySample(NamedTuple):
    population: int
    users: set[int]


def history_groups(
        path: str,
        history_end: int,
        batch_size: int = 262_144
) -> dict[str, set[int]]:

    known: set[int] = set()
    liked_by_user: dict[int, set[int]] = {}

    for batch in read_ratings_batches(
        path,
        batch_size,
        include_user_id=True,
    ):
        history = batch["timestamp"] < history_end
        known.update(batch.loc[history, "userId"].unique().tolist())

        positive = batch.loc[
            history & (batch["rating"] >= RATING_THRESHOLD),
            ["userId", "movieId"],
        ]

        for user_id, movie_id in positive.itertuples(
            index=False,
            name=None,
        ):
            if user_id not in liked_by_user:
                liked_by_user[user_id] = set()

            liked = liked_by_user[user_id]

            if len(liked) <= SHORT_HISTORY_LIMIT:
                liked.add(movie_id)

    short = {
        user_id
        for user_id, liked in liked_by_user.items()
        if len(liked) <= SHORT_HISTORY_LIMIT
    }

    return {
        "cold": known.difference(liked_by_user),
        "short": short,
        "long": liked_by_user.keys() - short,
    }


def sample_groups(
        groups: dict[str, set[int]],
        per_group: int,
        seed: int
) -> dict[str, HistorySample]:

    if per_group <= 0:
        raise ValueError("Размер выборки должен быть положительным")

    rng = Random(seed)
    samples = {}

    for group in sorted(groups):
        users = groups[group]

        selected = rng.sample(
            sorted(users),
            min(per_group, len(users)),
        )

        samples[group] = HistorySample(
            len(users),
            set(selected),
        )

    return samples


class WeightedMetric(MetricDifference):
    popularity: float
    knn: float


def weighted_metrics(
        samples: dict[str, HistorySample],
        baseline: RecommendationExperiment,
        personal: RecommendationExperiment,
        *,
        seed: int,
        repeats: int
) -> dict[str, WeightedMetric | None]:

    if repeats < 2:
        raise ValueError("Для интервала нужны повторные выборки")

    requested = set().union(*(
        sample.users
        for sample in samples.values()
    ))

    if (
        len(requested) != sum(
            len(sample.users)
            for sample in samples.values()
        ) or
        requested != baseline["users"].keys() or
        requested != personal["users"].keys()
    ):
        raise ValueError(
            "В группах и отчётах нужны одни и те же люди без повторов"
        )

    rng = np.random.default_rng(seed)
    totals = np.zeros(5)
    draws = np.zeros((repeats, 5))

    evaluated = 0
    can_estimate = True

    for group in sorted(samples):
        population, users = samples[group]
        size = len(users)

        if population < size or (population and not size):
            raise ValueError("Неверный размер группы или выборки")

        if not size:
            continue

        # единица в первом столбце означает, что у зрителя есть цели
        values = np.zeros((size, 5))

        for i, user_id in enumerate(sorted(users)):
            left = baseline["users"][user_id]
            right = personal["users"][user_id]

            if left["targets_count"] != right["targets_count"]:
                raise ValueError("Для сопоставления нужны одинаковые цели")

            if left["targets_count"]:
                pair = (
                    left["ndcg"],
                    right["ndcg"],
                    left["recall"],
                    right["recall"],
                )

                if None in pair:
                    raise ValueError("Для человека с целями нужны обе метрики")

                values[i] = (1, *pair)
                evaluated += 1

        # умножая среднее на размер страты, даём каждому зрителю вес N_h/n_h
        mean = values.mean(axis=0)
        totals += population * mean
        draws += population * mean

        if size == population:
            continue

        if size == 1:
            can_estimate = False
            continue

        # учитываем, что внутри страты зрителей отбирали без возвращения
        correction = sqrt(1 - size / population)

        for start in range(0, repeats, 128):
            block = draws[start : start + 128]

            indices = rng.integers(
                size,
                size=(len(block), size - 1),
            )

            block += (
                population * correction * (values[indices].mean(axis=1) - mean)
            )

    if not evaluated:
        return {
            "ndcg": None,
            "recall": None,
        }

    result: dict[str, WeightedMetric | None] = {}

    for metric, column in (("ndcg", 1), ("recall", 3)):
        base = totals[column] / totals[0]
        knn = totals[column + 1] / totals[0]

        interval = None

        if can_estimate and evaluated > 1 and np.all(draws[:, 0] > 0):
            delta = (draws[:, column + 1] - draws[:, column]) / draws[:, 0]

            interval = np.quantile(
                delta,
                [0.025, 0.975],
            ).tolist()

        result[metric] = {
            "popularity": float(base),
            "knn": float(knn),
            "mean_difference": float(knn - base),
            "interval_95": interval,
        }

    return result
