"""обучение и проверка двухэтапной модели рекомендаций на MovieLens"""

import json
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import duckdb

from movie_assistant import ROOT
from movie_assistant.datasets.ranking import (
    build_window,
    load_ratings,
)
from movie_assistant.evaluation.ranking import (
    CohortReport,
    WindowSummary,
    cohort,
    summarize_window,
)
from movie_assistant.models.reranking import (
    FEATURES,
    RankerScorer,
    TuningReport,
    train_models,
)
from scripts.compare_short_history import paired_intervals


class RankingExperimentReport(TypedDict):
    seed: int
    active_days: int
    per_source: int
    top_k: int
    features: list[str]
    train_2018: CohortReport
    validation_2019: CohortReport
    tuning: TuningReport
    tuning_seconds: float
    tests: dict[str, WindowSummary]


def run(
        folder: Path,
        output: Path
) -> RankingExperimentReport:

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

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

        started = perf_counter()

        models, tuning = train_models(
            train,
            validation,
        )

        report: RankingExperimentReport = {
            "seed": 42,
            "active_days": 90,
            "per_source": 40,
            "top_k": 5,
            "features": FEATURES,
            "train_2018": cohort(train),
            "validation_2019": cohort(validation),
            "tuning": tuning,
            "tuning_seconds": perf_counter() - started,
            "tests": {},
        }

        del train, validation

        for year in (2020, 2021, 2022):
            window = build_window(
                db,
                folder,
                year=year,
                sample=600,
            )

            result, reports = summarize_window(
                window,
                models,
            )

            result["ranker_minus_hybrid"] = paired_intervals(
                reports["hybrid"],
                reports["ranker"],
            )

            result["hybrid_minus_audience"] = paired_intervals(
                reports["audience"],
                reports["hybrid"],
            )

            report["tests"][str(year)] = result

            print(
                year,
                "NDCG@5",
                result["groups"]["all"]["methods"]["ranker"]["ndcg"],
                flush=True,
            )

    ranker = models["ranker"]

    if not isinstance(ranker, RankerScorer):
        raise TypeError("Модель ranker должна быть CatBoostRanker")

    ranker.model.save_model(str(output / "ranker.cbm"))

    (output / "summary.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    return report


if __name__ == "__main__":
    run(
        ROOT / "data",
        ROOT / "results/ranking",
    )
