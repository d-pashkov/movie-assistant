"""проверка kNN за три года на зрителях с историей до начала каждого года"""

import json
from datetime import (
    datetime,
    UTC,
)
from pathlib import Path
from typing import TypedDict

from movie_assistant.evaluation.comparison import (
    compare_period,
    SHORT_HISTORY_LIMIT,
)
from movie_assistant.datasets.data import RATING_THRESHOLD
from movie_assistant.schemas import (
    PeriodComparison,
    PeriodSummary,
)
from scripts.compare_knn import (
    ROOT,
    TOP_K,
    summarize_period,
)
from scripts.compare_short_history import (
    BEST_K,
    SEED,
)
from movie_assistant.evaluation.temporal_validation import (
    HistorySample,
    WeightedMetric,
    history_groups,
    sample_groups,
    weighted_metrics,
)


YEARS = (2020, 2021, 2022)
PER_GROUP = 1_000
REPEATS = 5_000


class FoldReport(TypedDict):
    year: int
    history_end: int
    evaluation_end: int
    sample_seed: int
    population: dict[str, int]
    sample: PeriodSummary
    weighted: dict[str, WeightedMetric | None]


def year_bounds(
        year: int
) -> tuple[int, int]:

    start = datetime(
        year,
        1,
        1,
        tzinfo=UTC,
    )

    end = datetime(
        year + 1,
        1,
        1,
        tzinfo=UTC,
    )

    return int(start.timestamp()), int(end.timestamp())


def summarize_fold(
        year: int,
        samples: dict[str, HistorySample],
        comparison: PeriodComparison
) -> FoldReport:

    start, end = year_bounds(year)

    return {
        "year": year,
        "history_end": start,
        "evaluation_end": end,
        "sample_seed": SEED + year,
        "population": {
            key: group.population
            for key, group in samples.items()
        },
        "sample": summarize_period(comparison),
        "weighted": weighted_metrics(
            samples,
            comparison["popularity"]["report"],
            comparison["knn_by_k"][BEST_K]["report"],
            seed=SEED,
            repeats=REPEATS,
        ),
    }


def run_fold(
        path: str,
        year: int
) -> FoldReport:

    start, end = year_bounds(year)

    samples = sample_groups(
        history_groups(
            path,
            start,
        ),
        PER_GROUP,
        SEED + year,
    )

    users = {
        user
        for group in samples.values()
        for user in group.users
    }

    comparison = compare_period(
        path,
        users,
        k_values=(BEST_K,),
        K=TOP_K,
        history_end=start,
        evaluation_end=end,
    )

    return summarize_fold(
        year,
        samples,
        comparison,
    )


def save_folds(
        folds: list[FoldReport],
        output_dir: Path
) -> Path:

    if tuple(fold["year"] for fold in folds) != YEARS:
        raise ValueError("Нужны все годы в хронологическом порядке")

    saved_at = datetime.now(UTC)

    result = {
        "saved_at": saved_at.isoformat(),
        "dataset": "MovieLens 32M",
        "fixed_k": BEST_K,
        "top_k": TOP_K,
        "rating_threshold": RATING_THRESHOLD,
        "short_history_limit": SHORT_HISTORY_LIMIT,
        "per_group": PER_GROUP,
        "bootstrap_repeats": REPEATS,
        "bootstrap_seed": SEED,
        "folds": folds,
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = output_dir / saved_at.strftime("%Y%m%dT%H%M%S%fZ.json")

    with path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    return path


def main() -> None:

    folds = []

    for year in YEARS:
        print(
            "Проверка за",
            year,
            flush=True,
        )

        fold = run_fold(
            str(ROOT / "data/ratings.csv"),
            year,
        )

        folds.append(fold)

        print(
            fold["weighted"],
            flush=True,
        )

    print(
        "Сохранено",
        save_folds(
            folds,
            ROOT / "results/temporal",
        ),
    )


if __name__ == "__main__":
    main()
