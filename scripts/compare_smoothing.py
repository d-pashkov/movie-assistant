"""сравнение Brier по всем фильмам и по фильмам с 1–5 оценками в обучении"""

from pathlib import Path

from movie_assistant.datasets.rating_stats import (
    add_validation_stats,
    calc_stats_by_period,
)
from movie_assistant.models.baselines import (
    test,
    train,
    validate,
)
from movie_assistant.schemas import RatingBrierReportRow


def compare_smoothing(
        path: str,
        batch_size: int = 262_144
) -> tuple[RatingBrierReportRow, RatingBrierReportRow]:

    train_stats, validation_stats, test_stats = calc_stats_by_period(
        path,
        batch_size,
    )

    if not train_stats or not validation_stats:
        raise ValueError(
            "Для сравнения сглаживания нужны обучение и валидация"
        )

    counts, global_p = train(train_stats)

    best_m, _ = validate(
        validation_stats,
        counts,
        global_p,
    )

    add_validation_stats(
        train_stats,
        validation_stats,
    )

    counts, global_p = train(train_stats)

    overall = test(
        test_stats,
        counts,
        global_p,
        best_m,
    )[0]

    rare = {
        movie_id: stats
        for movie_id, stats in test_stats.items()
        if movie_id in counts
        and 1 <= counts[movie_id].movie_ratings_count <= 5
    }

    group = test(
        rare,
        counts,
        global_p,
        best_m,
    )[0]

    group["group"] = "1–5"

    return overall, group


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data/ratings.csv"

    for row in compare_smoothing(str(path)):
        print(row)
