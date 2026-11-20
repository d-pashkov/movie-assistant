from math import fsum
from movie_assistant.evaluation.metrics import report_rating_mse_by_movie_group
from movie_assistant.schemas import RatingExperiment
from typing import (
    Optional,
)

from movie_assistant.models.baselines import (
    SMOOTHING_WEIGHTS,
    train,
    validate,
    test,
)
from movie_assistant.datasets.rating_stats import (
    calc_num_of_ratings,
    calc_stats_by_period,
    add_validation_stats,
)


def run_rating_experiment(
        path: str,
        batch_size: int = 262_144
) -> RatingExperiment:

    train_stats, validation_stats, test_stats = calc_stats_by_period(
        path,
        batch_size,
    )

    early = calc_num_of_ratings(train_stats)
    validation = calc_num_of_ratings(validation_stats)

    best_m = None

    validation_scores: dict[float, Optional[float]] = dict.fromkeys(
        SMOOTHING_WEIGHTS
    )

    if early.ratings_count and validation.ratings_count:
        counts, global_p = train(train_stats)

        best_m, scores = validate(
            validation_stats,
            counts,
            global_p,
        )

        validation_scores.update(scores)

    train_count = early.ratings_count + validation.ratings_count

    if not train_count:
        raise ValueError("Для эксперимента нужны оценки до начала теста")

    add_validation_stats(
        train_stats,
        validation_stats,
    )

    counts, global_p = train(train_stats)

    brier_report = test(
        test_stats,
        counts,
        global_p,
        best_m,
    )

    global_mean_rating = (
        fsum(
            stats["movie_ratings_sum"]
            for stats in train_stats.values()
        )
        / train_count
    )

    mse_report = report_rating_mse_by_movie_group(
        test_stats,
        train_stats,
        global_mean_rating,
        include_all=True,
    )

    return {
        "training": {
            "train_rating_count": train_count,
            "train_high_rating_count": early.high_ratings_count
            + validation.high_ratings_count,
            "global_high_rating_probability": global_p,
        },
        "selection": {
            "training_rating_count": early.ratings_count,
            "validation_rating_count": validation.ratings_count,
            "test_rating_count": brier_report[0]["rating_count"],
            "validation_brier_by_m": validation_scores,
            "best_m": best_m,
        },
        "brier": brier_report,
        "mse": mse_report,
    }
