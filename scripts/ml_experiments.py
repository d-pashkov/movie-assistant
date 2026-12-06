"""подбор параметров CatBoostRanker по данным за 2018 и 2019 годы"""

import json
from pathlib import Path

import duckdb

from movie_assistant import ROOT
from movie_assistant.datasets.ranking import (
    build_window,
    load_ratings,
)
from movie_assistant.evaluation.ml_experiments import (
    StudyReport,
    run_study,
)


def run(
        folder: Path,
        output: Path
) -> StudyReport:

    with duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "2GB",
        }
    ) as db:
        load_ratings(
            db,
            folder / "ratings.csv",
        )

        train = build_window(
            db,
            folder,
            year=2018,
            sample=1200,
        )

        validation = build_window(
            db,
            folder,
            year=2019,
            sample=600,
        )

    report = run_study(
        train,
        validation,
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output / "summary.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return report


if __name__ == "__main__":
    result = run(
        ROOT / "data",
        ROOT / "results/ml_experiments",
    )

    for method, trials in result["search"].items():
        print(
            method,
            max(trial["ndcg"] for trial in trials),
        )
