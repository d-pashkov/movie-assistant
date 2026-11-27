"""проверка рекомендаций для зрителей с 1–5 высоко оценёнными фильмами"""

import json
from datetime import (
    datetime,
    UTC,
)

import numpy as np

from movie_assistant.evaluation.comparison import (
    compare_period,
    SHORT_HISTORY_LIMIT,
)
from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    TEST_START,
)
from movie_assistant.evaluation.temporal_validation import history_groups
from scripts.compare_knn import (
    ROOT,
    TEST_END,
    TOP_K,
    summarize_period,
)
from movie_assistant.schemas import (
    RecommendationExperiment,
    PairedIntervals,
    MetricDifference,
)


BEST_K = (
    5  # k выбрали на валидации 2019 года и не подбирали заново для этой группы
)

REPEATS = 20_000
SEED = 42


def select_short_history_users(
        path: str,
        batch_size: int = 262_144
) -> set[int]:

    return history_groups(
        path,
        TEST_START,
        batch_size,
    )["short"]


def paired_intervals(
        baseline: RecommendationExperiment,
        personal: RecommendationExperiment
) -> PairedIntervals:

    if baseline["users"].keys() != personal["users"].keys():
        raise ValueError("Группы получателей не совпадают")

    differences = []

    for user_id in sorted(baseline["users"]):
        left = baseline["users"][user_id]
        right = personal["users"][user_id]

        if left["targets_count"] != right["targets_count"]:
            raise ValueError("Для сравнения нужны одни и те же цели")

        if not left["targets_count"]:
            continue

        if (
            left["ndcg"] is None or
            right["ndcg"] is None or
            left["recall"] is None or
            right["recall"] is None
        ):
            raise ValueError("Для пользователя с целями нужны обе метрики")

        differences.append(
            (right["ndcg"] - left["ndcg"], right["recall"] - left["recall"])
        )

    if not differences:
        return {
            "users_count": 0,
            "ndcg": None,
            "recall": None,
        }

    values = np.asarray(differences)
    means = values.mean(axis=0)

    intervals = None

    if len(values) > 1:
        rng = np.random.default_rng(SEED)
        samples = np.empty((REPEATS, 2))

        for start in range(0, REPEATS, 256):
            block = samples[start : start + 256]

            indices = rng.integers(
                len(values),
                size=(len(block), len(values)),
            )

            block[:] = values[indices].mean(axis=1)

        intervals = np.quantile(
            samples,
            [0.025, 0.975],
            axis=0,
        )

    def difference(
            column: int
    ) -> MetricDifference:

        return {
            "mean_difference": float(means[column]),
            "interval_95": intervals[:, column].tolist()
            if intervals is not None
            else None,
        }

    return {
        "users_count": len(values),
        "ndcg": difference(0),
        "recall": difference(1),
    }


def main() -> None:

    path = str(ROOT / "data/ratings.csv")
    users = select_short_history_users(path)

    print(
        "Получателей с короткой историей:",
        len(users),
        flush=True,
    )

    comparison = compare_period(
        path,
        users,
        k_values=(BEST_K,),
        K=TOP_K,
        history_end=TEST_START,
        evaluation_end=TEST_END,
    )

    model = comparison["knn_by_k"][BEST_K]

    paired = paired_intervals(
        comparison["popularity"]["report"],
        model["report"],
    )

    saved_at = datetime.now(UTC)

    results = {
        "saved_at": saved_at.isoformat(),
        "dataset": "MovieLens 32M",
        "history_end": TEST_START,
        "evaluation_end": TEST_END,
        "rating_threshold": RATING_THRESHOLD,
        "liked_count_range": [1, SHORT_HISTORY_LIMIT],
        "top_k": TOP_K,
        "fixed_k": BEST_K,
        "test": summarize_period(comparison),
        "paired_bootstrap": {
            "repeats": REPEATS,
            "seed": SEED,
            **paired,
        },
    }

    output_dir = ROOT / "results/short_history"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = output_dir / saved_at.strftime("%Y%m%dT%H%M%S%fZ.json")

    with output.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    print(
        "Оценено пользователей:",
        paired["users_count"],
    )

    print(
        "Разница kNN и популярности:",
        paired,
    )

    print(
        "Сохранено",
        output,
    )


if __name__ == "__main__":
    main()
