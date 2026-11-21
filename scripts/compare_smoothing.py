"""сравнение Brier по всем фильмам и по фильмам с 1–5 оценками в обучении"""

from pathlib import Path

from movie_assistant.models.baselines import test
from movie_assistant.evaluation.rating_experiment import (
    prepare_rating_experiment,
)
from movie_assistant.schemas import RatingBrierReportRow


def compare_smoothing(
        path: str,
        batch_size: int = 262_144
) -> tuple[RatingBrierReportRow, RatingBrierReportRow]:

    prepared = prepare_rating_experiment(
        path,
        batch_size,
    )

    best_m = prepared.selection["best_m"]

    if best_m is None:
        raise ValueError(
            "Для сравнения сглаживания нужны обучение и валидация"
        )

    rare = {
        movie_id: stats
        for movie_id, stats in prepared.test_stats.items()
        if movie_id in prepared.counts
        and 1 <= prepared.counts[movie_id].movie_ratings_count <= 5
    }

    global_p = prepared.training["global_high_rating_probability"]

    group = test(
        rare,
        prepared.counts,
        global_p,
        best_m,
    )[0]

    group["group"] = "1–5"

    return prepared.brier[0], group


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data/ratings.csv"

    for row in compare_smoothing(str(path)):
        print(row)
