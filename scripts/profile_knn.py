"""замеры времени по этапам kNN для зрителей с первыми ID в MovieLens"""

import json
import sys
from argparse import ArgumentParser
from hashlib import sha256
from time import perf_counter

from movie_assistant.datasets.data import TEST_START
from movie_assistant.evaluation.experiments import (
    prepare_recommendation_data,
    evaluate_recommendations,
)
from movie_assistant.models.recommendations import (
    collect_neighbors_by_user,
    score_neighbors,
    sort_movies_by_ratings_count,
    build_knn_recommendations,
)
from movie_assistant.schemas import KnnIndex
from scripts.compare_knn import (
    ROOT,
    TEST_END,
    TOP_K,
)
from scripts.compare_short_history import BEST_K


def peak_rss_bytes() -> int | None:

    if sys.platform not in ("darwin", "linux"):
        return None

    from resource import (
        getrusage,
        RUSAGE_SELF,
    )

    value = getrusage(RUSAGE_SELF).ru_maxrss

    return value if sys.platform == "darwin" else value * 1024


def profile_knn(
        path: str,
        users_count: int
) -> dict[str, int | float | str | None]:

    if users_count <= 0:
        raise ValueError("Нужен хотя бы один получатель")

    users = set(range(1, users_count + 1))

    index: KnnIndex = {
        "users_by_movie": {},
        "movies_by_user": {},
    }

    start = perf_counter()

    popularity, rated, future = prepare_recommendation_data(
        path,
        users,
        index=index,
        history_end=TEST_START,
        evaluation_end=TEST_END,
    )

    indexed = perf_counter()

    neighbors = collect_neighbors_by_user(
        index,
        rated,
        BEST_K,
    )

    collected = perf_counter()

    order = sort_movies_by_ratings_count(popularity)

    rankings = {}

    for user_id in users:
        scores = score_neighbors(
            neighbors[user_id],
            BEST_K,
            include_contributions=False,
        )

        rankings[user_id], _ = build_knn_recommendations(
            scores,
            rated[user_id],
            order,
            TOP_K,
        )

    ranked = perf_counter()

    report = evaluate_recommendations(
        recommendations_by_user=rankings,
        rated_movies_by_user=rated,
        validation_high_rated_movies_by_user=future,
        movie_popularity=popularity,
        K=TOP_K,
    )

    finished = perf_counter()

    return {
        "users": users_count,
        "k": BEST_K,
        "top_k": TOP_K,
        "history_end": TEST_START,
        "evaluation_end": TEST_END,
        "index_seconds": indexed - start,
        "neighbors_seconds": collected - indexed,
        "ranking_seconds": ranked - collected,
        "evaluation_seconds": finished - ranked,
        "total_seconds": finished - start,
        "peak_rss_bytes": peak_rss_bytes(),
        "distinct_sources": len(
            {
                movie
                for row in neighbors.values()
                for movie in row
            }
        ),
        "ndcg": report["mean_ndcg"],
        "rankings_sha256": sha256(
            json.dumps(
                rankings,
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    }


def main() -> None:

    parser = ArgumentParser()

    parser.add_argument(
        "--users",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--ratings",
        default=str(ROOT / "data/ratings.csv"),
    )

    args = parser.parse_args()

    print(
        json.dumps(
            profile_knn(
                args.ratings,
                args.users,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
