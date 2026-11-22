"""ошибка в баллах и диагностика вероятности высокой оценки среди поставленных"""

import json
from math import fsum
from typing import cast

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_auc_score,
)

from movie_assistant import ROOT
from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    TEST_START,
    read_ratings_batches,
)
from movie_assistant.evaluation.rating_experiment import (
    prepare_rating_experiment,
)
from movie_assistant.models.baselines import (
    compute_smoothed_high_rating_probability,
)


def classification_metrics(
        probabilities: np.ndarray,
        high: np.ndarray,
        total: np.ndarray
) -> dict:
    """Каждая вероятность относится к total оценкам фильма, из них high высоких."""

    if (
        probabilities.ndim != 1 or
        high.shape != probabilities.shape or
        total.shape != probabilities.shape or
        not np.isfinite(probabilities).all() or
        np.any((probabilities < 0) | (probabilities > 1)) or
        not np.issubdtype(
            high.dtype,
            np.integer,
        ) or
        not np.issubdtype(
            total.dtype,
            np.integer,
        ) or
        np.any((high < 0) | (high > total) | (total <= 0)) or
        not len(total)
    ):
        raise ValueError("Нужны вероятности и непустые счётчики оценок")

    positive = probabilities >= 0.5
    low = total - high
    tp = int(high[positive].sum())
    fp = int(low[positive].sum())
    fn = int(high[~positive].sum())
    tn = int(low[~positive].sum())

    roc = pr = None

    if tp + fn and tn + fp:
        # Две взвешенные строки на фильм вместо массива всех оценок.
        weights = np.concatenate((high, low))

        scores = np.tile(
            probabilities,
            2,
        )

        labels = np.repeat(
            [1, 0],
            len(high),
        )

        roc = cast(
            float,
            roc_auc_score(
                labels,
                scores,
                sample_weight=weights,
            ),
        )

        precision, recall, _ = precision_recall_curve(
            labels,
            scores,
            sample_weight=weights,
        )

        pr = float(
            auc(
                recall,
                precision,
            )
        )

    # Крайняя правая корзина включает вероятность 1.
    bins = np.minimum(
        (probabilities * 10).astype(int),
        9,
    )

    calibration = []

    for index in np.unique(bins):
        selected = bins == index
        size = int(total[selected].sum())

        calibration.append(
            {
                "bin": int(index),
                "count": size,
                "predicted": float(
                    np.average(
                        probabilities[selected],
                        weights=total[selected],
                    )
                ),
                "observed": int(high[selected].sum()) / size,
            }
        )

    return {
        "threshold": 0.5,
        "positive_rate": (tp + fn) / int(total.sum()),
        "confusion": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "roc_auc": roc,
        "pr_auc": pr,
        "calibration": calibration,
    }


def diagnose_ratings(
        path: str,
        batch_size: int = 262_144
) -> dict:

    data = prepare_rating_experiment(
        path,
        batch_size,
    )

    weight = data.selection["best_m"]

    if weight is None or not data.test_stats:
        raise ValueError("Нужны оценки на обучении, валидации и тесте")

    train = data.train_stats

    global_mean = (
        fsum(
            row["movie_ratings_sum"]
            for row in train.values()
        )
        / data.training["train_rating_count"]
    )

    movie_means = pd.Series(
        {
            mid: row["movie_ratings_mean"]
            for mid, row in train.items()
        }
    )

    # Сумм и квадратов оценок недостаточно для абсолютных отклонений.
    global_error = movie_error = 0.0
    count = 0

    for batch in read_ratings_batches(
        path,
        batch_size,
    ):
        test = batch.loc[batch.timestamp >= TEST_START]
        if test.empty:
            continue

        actual = test.rating.to_numpy()

        predictions = (
            test.movieId.map(movie_means).fillna(global_mean).to_numpy()
        )

        count += len(actual)
        global_error += float(np.abs(actual - global_mean).sum())
        movie_error += float(np.abs(actual - predictions).sum())

    if count != data.selection["test_rating_count"]:
        raise ValueError("Число тестовых оценок изменилось между проходами")

    probabilities = np.array(
        [
            compute_smoothed_high_rating_probability(
                data.counts,
                mid,
                data.training["global_high_rating_probability"],
                weight,
            )
            for mid in data.test_stats
        ]
    )

    high = np.array(
        [
            s["movie_high_ratings_count"]
            for s in data.test_stats.values()
        ]
    )

    total = np.array(
        [
            s["movie_ratings_count"]
            for s in data.test_stats.values()
        ]
    )

    return {
        "test_start": TEST_START,
        "ratings": count,
        "global_mae": global_error / count,
        "movie_mae": movie_error / count,
        "high_rating": RATING_THRESHOLD,
        "smoothing": weight,
        "classification": classification_metrics(
            probabilities,
            high,
            total,
        ),
    }


if __name__ == "__main__":
    report = diagnose_ratings(str(ROOT / "data/ratings.csv"))
    output = ROOT / "results/comparison/ratings.json"

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    print(output)
