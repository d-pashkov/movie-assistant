"""пример прогноза оценок и подбора фильмов на вымышленных данных"""

from pathlib import Path

from movie_assistant.evaluation.experiments import (
    run_rating_experiment,
    run_recommendation_experiment,
    run_knn_experiment,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ratings.csv"


KNN_SAMPLE = SAMPLE.with_name("knn_ratings.csv")


def show_knn_example() -> None:

    users = {7, 9}

    popularity = run_recommendation_experiment(
        str(KNN_SAMPLE),
        users,
        K=4,
    )

    knn = run_knn_experiment(
        str(KNN_SAMPLE),
        users,
        k=2,
        K=4,
    )

    print("Персонализация на 22 вымышленных оценках, k = 2, K = 4")

    for user_id in sorted(users):
        baseline = popularity["users"][user_id]
        result = knn["report"]["users"][user_id]
        details = knn["details"][user_id]

        print(
            f"Пользователь {user_id}. Популярность {baseline['recommendations']}, "
            f"kNN {result['recommendations']}"
        )

        print(
            "Персональных мест:",
            details["personal_count"],
            "Добор:",
            result["recommendations"][details["personal_count"] :],
        )

        if details["leaders"]:
            first = result["recommendations"][0]
            leader = details["leaders"][first]

            parts = [
                f"{score:.6f} от фильма {source}"
                for source, score in leader["contributions"].items()
            ]

            print(
                f"Лидер {first} получил {leader['score']:.6f} из вкладов",
                " + ".join(parts),
            )

        if result["ndcg"] is None:
            print("Нет доступных целей для оценки")
        else:
            print(
                "NDCG@4 популярности и kNN:",
                baseline["ndcg"],
                result["ndcg"],
            )


def main() -> None:

    show_knn_example()

    report = run_rating_experiment(str(SAMPLE))
    row = report["brier"][0]

    print(
        "Пример на 11 вымышленных оценках. Результаты не характеризуют MovieLens."
    )

    print(
        "Лучший вес:",
        report["selection"]["best_m"],
    )

    print(
        "Brier на трёх тестовых оценках:",
        row["smoothed_brier"],
    )

    ranking = run_recommendation_experiment(
        str(SAMPLE),
        user_ids={1, 2, 3},
        K=2,
    )

    for user_id, result in sorted(ranking["users"].items()):
        print(f"Пользователь {user_id} → фильмы {result['recommendations']}")

    print(
        "Recall@2:",
        ranking["mean_recall"],
        "NDCG@2:",
        ranking["mean_ndcg"],
    )


if __name__ == "__main__":
    main()
