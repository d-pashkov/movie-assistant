from pathlib import Path
from typing import Optional

from movie_assistant.evaluation.experiments import run_rating_experiment
from movie_assistant.schemas import RatingExperiment


def _round_score(
        score: Optional[float]
) -> Optional[float]:

    return round(score, 9) if score is not None else None


def print_rating_experiment(
        report: RatingExperiment
) -> None:

    training = report["training"]
    selection = report["selection"]

    print(
        {
            **training,
            "global_high_rating_probability": _round_score(
                training["global_high_rating_probability"]
            ),
        }
    )

    print(
        {
            **selection,
            "validation_brier_by_m": {
                m: _round_score(score)
                for m, score in selection["validation_brier_by_m"].items()
            },
        }
    )

    for row in report["brier"]:
        print(
            {
                "group": row["group"],
                "rating_count": row["rating_count"],
                "global_brier": _round_score(row["global_brier"]),
                "movie_brier": _round_score(row["movie_brier"]),
                "smoothed_brier": _round_score(row["smoothed_brier"]),
            }
        )

    for mse_row in report["mse"][1:]:
        print(mse_row)

    print(
        "MSE общей средней:",
        report["mse"][0]["global_mse"],
    )

    print(
        "MSE по фильму:",
        report["mse"][0]["local_mse"],
    )


if __name__ == "__main__":
    path = Path("data/ratings.csv")

    if not path.is_file():
        path = Path(__file__).parent / path

    print_rating_experiment(run_rating_experiment(str(path)))
