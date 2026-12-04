"""считаем, сколько целей теряем при отборе кандидатов и при ранжировании"""

from collections.abc import Mapping
from time import perf_counter
from typing import (
    NotRequired,
    TypedDict,
)

import numpy as np

from movie_assistant.datasets.ranking import Window
from movie_assistant.evaluation.experiments import evaluate_recommendations
from movie_assistant.models.reranking import (
    ScoringModel,
    labels,
    rank_users,
    top_five,
)
from movie_assistant.schemas import (
    PairedIntervals,
    RecommendationExperiment,
)


class CohortReport(TypedDict):
    users: int
    with_targets: int
    targets: int
    candidate_rows: int
    positive_rows: int
    catalog: int
    retrieved_users: int


class LatencySummary(TypedDict):
    median: float
    p95: float


class RetrievalSummary(TypedDict):
    mean_recall: float | None
    mean_size: float
    hits: int


class MethodSummary(TypedDict):
    ndcg: float | None
    recall: float | None
    hits: int
    unique: int
    positions: int
    head_share: float | None


class GroupSummary(TypedDict):
    users: int
    with_targets: int
    targets: int
    retrieved: int
    methods: dict[str, MethodSummary]


class WindowSummary(CohortReport):
    preparation_s: float
    latency_ms: dict[str, LatencySummary]
    retrieval: dict[str, RetrievalSummary]
    groups: dict[str, GroupSummary]
    ranker_minus_hybrid: NotRequired[PairedIntervals]
    hybrid_minus_audience: NotRequired[PairedIntervals]


def _retrieval_summary(
        window: Window,
        pools: dict[str, dict[int, set[int]]]
) -> dict[str, RetrievalSummary]:

    result: dict[str, RetrievalSummary] = {}

    for source, by_user in pools.items():
        recalls = [
            len(by_user[user_id] & targets) / len(targets)
            for user_id, targets in window.targets.items()
            if targets
        ]

        result[source] = {
            "mean_recall": float(np.mean(recalls)) if recalls else None,
            "mean_size": float(
                np.mean([
                    len(pool)
                    for pool in by_user.values()
                ])
            ),
            "hits": sum(
                len(by_user[user_id] & targets)
                for user_id, targets in window.targets.items()
            ),
        }

    return result


def _group_summary(
        window: Window,
        rankings: dict[str, dict[int, list[int]]],
        pools: dict[str, dict[int, set[int]]],
        counts: dict[int, int],
        head: set[int],
        cold: set[int]
) -> tuple[dict[str, GroupSummary], dict[str, RecommendationExperiment]]:

    groups = {
        "all": list(window.targets),
        "0-5": [
            user_id
            for user_id, count in window.liked_counts.items()
            if count <= 5
        ],
        "6-50": [
            user_id
            for user_id, count in window.liked_counts.items()
            if 5 < count <= 50
        ],
        "51+": [
            user_id
            for user_id, count in window.liked_counts.items()
            if count > 50
        ],
        "cold": list(window.targets),
    }

    summaries: dict[str, GroupSummary] = {}
    all_reports: dict[str, RecommendationExperiment] = {}

    for group, users in groups.items():
        targets = {
            user_id: (
                window.targets[user_id] & cold
                if group == "cold"
                else window.targets[user_id]
            )
            for user_id in users
        }

        rows: dict[str, MethodSummary] = {}

        summaries[group] = {
            "users": len(users),
            "with_targets": sum(
                map(
                    bool,
                    targets.values(),
                )
            ),
            "targets": sum(
                map(
                    len,
                    targets.values(),
                )
            ),
            "retrieved": sum(
                len(pools["union"][user_id] & goals)
                for user_id, goals in targets.items()
            ),
            "methods": rows,
        }

        for name, recommendations in rankings.items():
            subset = {
                user_id: recommendations[user_id]
                for user_id in users
            }

            report = evaluate_recommendations(
                recommendations_by_user=subset,
                rated_movies_by_user={
                    user_id: set()
                    for user_id in users
                },
                validation_high_rated_movies_by_user=targets,
                movie_popularity=counts,
                K=5,
            )

            if group == "all":
                all_reports[name] = report

            shown = [
                movie_id
                for movie_ids in subset.values()
                for movie_id in movie_ids
                if group != "cold" or movie_id in cold
            ]

            rows[name] = {
                "ndcg": report["mean_ndcg"],
                "recall": report["mean_recall"],
                "hits": report["total_hits_count"],
                "unique": len(set(shown)),
                "positions": len(shown),
                "head_share": (
                    sum(
                        movie_id in head
                        for movie_id in shown
                    ) / len(shown)
                    if shown
                    else None
                ),
            }

    return summaries, all_reports


def cohort(
        window: Window
) -> CohortReport:

    candidate_labels = labels(window)

    retrieved_users = window.candidates.loc[
        candidate_labels == 1, "uid"
    ].nunique()

    return {
        "users": len(window.targets),
        "with_targets": sum(
            map(
                bool,
                window.targets.values(),
            )
        ),
        "targets": sum(
            map(
                len,
                window.targets.values(),
            )
        ),

        "candidate_rows": len(candidate_labels),
        "positive_rows": int(candidate_labels.sum()),
        "catalog": len(window.catalog.ids),
        "retrieved_users": int(retrieved_users),
    }


def summarize_window(
        window: Window,
        models: Mapping[str, ScoringModel]
) -> tuple[WindowSummary, dict[str, RecommendationExperiment]]:

    df = window.candidates

    counts = dict(
        zip(
            window.catalog.ids,
            window.catalog.popularity.tolist(),
        )
    )

    head_size = int(np.ceil(len(counts) * 0.01))

    head = {
        window.catalog.ids[i]
        for i in window.catalog.order[:head_size]
    }

    cold = {
        movie_id
        for movie_id, rating_count in counts.items()
        if not rating_count
    }

    sources = [
        column.removesuffix("_rank")
        for column in df.columns
        if column.endswith("_rank")
    ]

    pools = {
        source: {}
        for source in [*sources, "union"]
    }

    rankings = {source: {} for source in sources}

    score_ms = []

    for _, frame in df.groupby(
        "uid",
        sort=False,
    ):
        user_id = int(frame.uid.iloc[0])
        pools["union"][user_id] = set(frame.mid)

        for source in sources:
            column = source + "_rank"
            selected_rows = frame.loc[frame[column] > 0]
            chosen = selected_rows.sort_values(column).mid.tolist()

            pools[source][user_id] = set(chosen)
            rankings[source][user_id] = chosen[:5]

        start = perf_counter()

        top_five(
            frame,
            models["ranker"].scores(frame),
        )

        score_ms.append((perf_counter() - start) * 1000)

    for name, model in models.items():
        rankings[name] = rank_users(
            window,
            model.scores(df),
        )

    result: WindowSummary = {
        **cohort(window),
        "preparation_s": window.preparation_s,
        "latency_ms": {},
        "retrieval": {},
        "groups": {},
    }

    combined_ms = np.add(
        window.generation_ms,
        score_ms,
    )

    times_by_stage = {
        "retrieval_and_features": window.generation_ms,
        "ranker_and_sort": score_ms,
        "combined": combined_ms,
    }

    result["latency_ms"] = {
        name: {
            "median": float(np.median(times)),
            "p95": float(
                np.percentile(
                    times,
                    95,
                )
            ),
        }
        for name, times in times_by_stage.items()
    }

    result["retrieval"] = _retrieval_summary(
        window,
        pools,
    )

    result["groups"], all_reports = _group_summary(
        window,
        rankings,
        pools,
        counts,
        head,
        cold,
    )

    return result, all_reports
