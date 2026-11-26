"""сравнение популярности и item-item kNN на двух временных отрезках"""

import json
from datetime import (
    datetime,
    UTC,
)
from pathlib import Path

from movie_assistant.evaluation.comparison import (
    compare_period,
    select_best_k,
    SHORT_HISTORY_LIMIT,
)
from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    VALIDATION_START,
    TEST_START,
)
from movie_assistant.schemas import (
    PeriodComparison,
    PeriodSummary,
)


ROOT = Path(__file__).resolve().parents[1]
TEST_END = 1735689600
K_VALUES = (5, 20, 50)
TOP_K = 5
USERS_COUNT = 1_000


def summarize_period(
        comparison: PeriodComparison
) -> PeriodSummary:

    popularity = comparison["popularity"]["report"]
    users = popularity["users"]

    models = {"popularity": comparison["popularity"]["groups"]}
    changes_by_k = {}

    users_with_hits = {
        "popularity": sum(
            user["hits_count"] > 0
            for user in users.values()
        )
    }

    for k, model in comparison["knn_by_k"].items():
        models[str(k)] = model["groups"]

        users_with_hits[str(k)] = sum(
            user["hits_count"] > 0
            for user in model["report"]["users"].values()
        )

        changes = {
            "better": 0,
            "same": 0,
            "worse": 0,
        }

        for user_id, user in users.items():
            baseline = user["ndcg"]
            ndcg = model["report"]["users"][user_id]["ndcg"]

            if baseline is None or ndcg is None:
                continue

            if ndcg > baseline:
                changes["better"] += 1
            elif ndcg < baseline:
                changes["worse"] += 1
            else:
                changes["same"] += 1

        changes_by_k[str(k)] = changes

    return {
        "targets_before_filtering": popularity[
            "total_targets_before_filtering"
        ],
        "targets_count": popularity["total_targets_count"],
        "models": models,
        "users_with_hits": users_with_hits,
        "ndcg_changes": changes_by_k,
    }


def save_results(
        validation: PeriodComparison,
        test: PeriodComparison,
        best_k: int,
        output_dir: Path
) -> Path:

    if (
        select_best_k(validation["knn_by_k"]) != best_k or
        set(test["knn_by_k"]) != {best_k}
    ):
        raise ValueError("Для теста нужен только победитель валидации")

    saved_at = datetime.now(UTC)

    results = {
        "saved_at": saved_at.isoformat(),
        "dataset": "MovieLens 32M",
        "first_user_id": 1,
        "last_user_id": USERS_COUNT,
        "rating_threshold": RATING_THRESHOLD,
        "short_history_limit": SHORT_HISTORY_LIMIT,
        "validation_start": VALIDATION_START,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "top_k": TOP_K,
        "k_values": K_VALUES,
        "best_k": best_k,
        "validation": summarize_period(validation),
        "test": summarize_period(test),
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
            results,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    return path


def main() -> None:

    path = str(ROOT / "data/ratings.csv")
    user_ids = set(range(1, USERS_COUNT + 1))

    print(
        "Валидация на MovieLens 32M…",
        flush=True,
    )

    validation = compare_period(
        path,
        user_ids,
        k_values=K_VALUES,
        K=TOP_K,
        history_end=VALIDATION_START,
        evaluation_end=TEST_START,
    )

    best_k = select_best_k(validation["knn_by_k"])

    if best_k is None:
        raise ValueError("Нет пользователей с целями на валидации")

    print(
        f"Выбрано k = {best_k}. Запускаю тест…",
        flush=True,
    )

    test = compare_period(
        path,
        user_ids,
        k_values=(best_k,),
        K=TOP_K,
        history_end=TEST_START,
        evaluation_end=TEST_END,
    )

    result_path = save_results(
        validation,
        test,
        best_k,
        ROOT / "results/knn",
    )

    print(
        "Сохранено",
        result_path,
    )


if __name__ == "__main__":
    main()
