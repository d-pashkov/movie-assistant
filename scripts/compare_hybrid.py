"""сравнение гибрида с моделями по жанрам и по аудитории на одних данных"""

import json
from pathlib import Path

from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    TEST_START,
    VALIDATION_START,
)
from movie_assistant.datasets.snapshot import (
    Snapshot,
    prepare_snapshot,
)
from movie_assistant.evaluation.hybrid_experiment import compare_models
from movie_assistant.schemas import RecommendationExperiment
from scripts.compare_knn import (
    ROOT,
    TEST_END,
    TOP_K,
)
from scripts.compare_short_history import (
    paired_intervals,
    REPEATS,
    SEED,
)

WEIGHTS = (0.05, 0.25, 0.5, 0.75, 0.95)
VALIDATION_USERS = (1, 5000)
TEST_USERS = (5001, 10000)


def select_weight(
        models: dict[str, RecommendationExperiment],
        weights: tuple[float, ...]
) -> float:

    scores = {
        w: models[f"hybrid_{w}"]["mean_ndcg"]
        for w in weights
    }

    valid = [
        (score, -w)
        for w, score in scores.items()
        if score is not None
    ]

    if not valid:
        raise ValueError("Нет целей на валидации")

    return -max(valid)[1]


def summarize(
        data: Snapshot,
        results: dict[str, dict[str, RecommendationExperiment]]
) -> dict:

    cold = {
        key
        for key, i in data.catalog.positions.items()
        if data.catalog.popularity[i] == 0
    }

    summary: dict = {
        "catalog": len(data.catalog.ids),
        "cold_catalog": len(cold),
        "users": len(data.rated),
    }

    for group, reports in results.items():
        rows = {}

        for name, report in reports.items():
            row = {
                key: value
                for key, value in report.items()
                if key != "users"
            }

            recs = [
                key
                for user in report["users"].values()
                for key in user["recommendations"]
            ]

            available = (
                cold if group == "cold" else data.catalog.positions.keys()
            )

            row["unique_recommended"] = len(set(recs) & available)

            row["coverage"] = (
                row["unique_recommended"] / len(available)
                if available
                else None
            )

            row["positions"] = sum(key in available for key in recs)
            rows[name] = row

        summary[group] = rows

    return summary


def run(
        folder: Path
) -> dict:

    users = set(
        range(
            VALIDATION_USERS[0],
            VALIDATION_USERS[1] + 1,
        )
    )

    validation = prepare_snapshot(
        folder,
        users,
        VALIDATION_START,
        TEST_START,
    )

    grid = compare_models(
        validation,
        WEIGHTS,
        TOP_K,
    )

    weight = select_weight(
        grid["all"],
        WEIGHTS,
    )

    report = {
        "dataset": "MovieLens 32M",
        "catalog": "known release year < cutoff year (retrospective proxy)",
        "threshold": RATING_THRESHOLD,
        "top_k": TOP_K,
        "validation_ids": VALIDATION_USERS,
        "test_ids": TEST_USERS,
        "missing_source": "profile mean over supported catalog items",
        "history_required": True,
        "boundaries_utc": [VALIDATION_START, TEST_START, TEST_END],
        "content_weights": WEIGHTS,
        "selected_weight": weight,
        "validation": summarize(
            validation,
            grid,
        ),
        "bootstrap_repeats": REPEATS,
        "seed": SEED,
    }

    del validation, grid

    users = set(range(TEST_USERS[0], TEST_USERS[1] + 1))

    test = prepare_snapshot(
        folder,
        users,
        TEST_START,
        TEST_END,
    )

    results = compare_models(
        test,
        (weight,),
        TOP_K,
    )

    report["test"] = summarize(
        test,
        results,
    )

    winner = f"hybrid_{weight}"

    report["hybrid_minus_baseline"] = {
        group: {
            name: paired_intervals(
                model,
                models[winner],
            )
            for name, model in models.items()
            if name != winner
        }
        for group, models in results.items()
    }

    return report


if __name__ == "__main__":
    print(
        json.dumps(
            run(ROOT / "data"),
            indent=2,
            allow_nan=False,
        )
    )
