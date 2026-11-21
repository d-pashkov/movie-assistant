from math import fsum

from movie_assistant.evaluation.rating_experiment import (
    prepare_rating_experiment,
)
from movie_assistant.evaluation.metrics import (
    report_rating_mse_by_movie_group,
)
from movie_assistant.schemas import (
    RatingExperiment,
)


def run_rating_experiment(
        path: str,
        batch_size: int = 262_144
) -> RatingExperiment:

    prepared = prepare_rating_experiment(
        path,
        batch_size,
    )

    global_mean_rating = (
        fsum(
            stats["movie_ratings_sum"]
            for stats in prepared.train_stats.values()
        )
        / prepared.training["train_rating_count"]
    )

    mse_report = report_rating_mse_by_movie_group(
        prepared.test_stats,
        prepared.train_stats,
        global_mean_rating,
        include_all=True,
    )

    return {
        "training": prepared.training,
        "selection": prepared.selection,
        "brier": prepared.brier,
        "mse": mse_report,
    }
