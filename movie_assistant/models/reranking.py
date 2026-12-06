"""кандидат получает метку 0, если за год зритель не оценил его высоко"""

from dataclasses import dataclass
from typing import (
    Protocol,
    TypedDict,
)

import numpy as np
import pandas as pd
from catboost import (
    CatBoostClassifier,
    CatBoostRanker,
    EFstrType,
    Pool,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import (
    Pipeline,
    make_pipeline,
)
from sklearn.preprocessing import StandardScaler

from movie_assistant.datasets.ranking import Window
from movie_assistant.evaluation.metrics import compute_ndcg_k


GROUPS = {
    "activity": [
        "user_mean_rating",
        "user_activity",
        "days_since_last_rating",
    ],
    "movie": ["movie_mean_rating", "movie_popularity", "movie_age"],
    "content": ["genre_affinity", "content_score"],
    "collaborative": ["knn_score", "audience_score", "als_score"],
}

FEATURES = [
    column
    for group in GROUPS.values()
    for column in group
]

GRID = {
    "logistic": [10.0, 1.0],
    "catboost": [4, 6],
    "ranker": [4, 6],
}


@dataclass
class RankerScorer:
    model: CatBoostRanker
    columns: list[str]

    def scores(
            self,
            frame: pd.DataFrame
    ) -> np.ndarray:

        return np.asarray(
            self.model.predict(
                frame[self.columns],
                thread_count=2,
            )
        )


@dataclass
class ClassifierScorer:
    model: CatBoostClassifier | Pipeline
    columns: list[str]

    def scores(
            self,
            frame: pd.DataFrame
    ) -> np.ndarray:

        return np.asarray(self.model.predict_proba(frame[self.columns]))[:, 1]


class ScoringModel(Protocol):
    def scores(
            self,
            frame: pd.DataFrame
    ) -> np.ndarray:

        raise NotImplementedError


class TrialReport(TypedDict):
    param: float
    ndcg: float
    trees: int | None


class SearchReport(TypedDict):
    parameter: str
    trials: list[TrialReport]
    best: TrialReport


class TuningReport(TypedDict):
    search: dict[str, SearchReport]
    without_group_ndcg: dict[str, float]
    importance_loss_change: dict[str, float]


def labels(
        window: Window
) -> np.ndarray:

    return np.fromiter(
        (
            mid in window.targets[uid]
            for uid, mid in zip(
                window.candidates.uid,
                window.candidates.mid,
            )
        ),
        dtype=np.int8,
    )


def top_five(
        frame: pd.DataFrame,
        scores: np.ndarray,
        blocked: set[int] | None = None
) -> list[int]:
    """исключаем запрещённые фильмы до выбора пятёрки для одного зрителя"""

    ids = frame.mid.to_numpy()

    if scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Для каждого кандидата нужен конечный балл")

    order = np.lexsort((ids, -frame.movie_popularity.to_numpy(), -scores))

    if blocked:
        order = order[
            ~np.isin(
                ids[order],
                list(blocked),
            )
        ]

    return ids[order[:5]].tolist()


def rank_users(
        window: Window,
        scores: np.ndarray
) -> dict[int, list[int]]:

    candidates = window.candidates
    if len(scores) != len(candidates):
        raise ValueError("Для каждого кандидата нужен балл")

    rankings = {}

    for positions in candidates.groupby(
        "uid",
        sort=False,
    ).indices.values():
        frame = candidates.iloc[positions]

        rankings[int(frame.uid.iloc[0])] = top_five(
            frame,
            scores[positions],
        )

    return rankings


def validation_ndcg(
        window: Window,
        scores: np.ndarray
) -> float:

    rankings = rank_users(
        window,
        scores,
    )

    values = [
        v
        for u, targets in window.targets.items()
        if (
            v := compute_ndcg_k(
                rankings[u],
                targets,
                5,
            )
        )
        is not None
    ]

    if not values:
        raise ValueError("Нет целей для проверки ранжирования")

    return float(np.mean(values))


def pair_pool(
        window: Window,
        columns: list[str]
) -> Pool:

    # для парного обучения нужны кандидаты с обеими метками у одного зрителя
    # validation_ndcg считает и цели, которые не попали в кандидаты
    y = labels(window)
    frame = window.candidates

    keep = (
        pd.Series(y)
        .groupby(
            frame.uid.to_numpy(),
            sort=False,
        )
        .transform("nunique")
        .eq(2)
        .to_numpy()
    )

    if not keep.any():
        raise ValueError("У ранжировщика нет групп с разными метками")

    kept = frame.iloc[np.flatnonzero(keep)].copy()
    kept["__label"] = y[keep]

    # CatBoost требует, чтобы строки одного зрителя шли подряд
    kept.sort_values(
        "uid",
        kind="stable",
        inplace=True,
    )

    return Pool(
        kept[columns],
        label=kept["__label"].to_numpy(),
        group_id=kept["uid"].to_numpy(),
    )


def fit_model(
        name: str,
        param: float,
        train: Window,
        validation: Window,
        columns: list[str]
) -> RankerScorer | ClassifierScorer:

    if train.year >= validation.year:
        raise ValueError("Обучение должно предшествовать валидации")

    common = dict(
        iterations=140,
        learning_rate=0.08,
        depth=int(param),
        l2_leaf_reg=5,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )

    if name == "logistic":
        model = make_pipeline(
            SimpleImputer(
                strategy="constant",
                fill_value=-1,
            ),
            StandardScaler(),
            LogisticRegression(
                alpha=param,
                max_iter=500,
            ),
        )

        model.fit(
            train.candidates[columns],
            labels(train),
        )

        return ClassifierScorer(
            model,
            columns,
        )
    elif name == "catboost":
        model = CatBoostClassifier(
            loss_function="Logloss",
            **common,
        )

        model.fit(
            train.candidates[columns],
            labels(train),
            eval_set=(validation.candidates[columns], labels(validation)),
            early_stopping_rounds=15,
        )

        return ClassifierScorer(
            model,
            columns,
        )
    elif name in ("ranker", "listwise"):
        model = CatBoostRanker(
            loss_function="PairLogit" if name == "ranker" else "QuerySoftMax",
            eval_metric="NDCG:top=5",
            **common,
        )

        model.fit(
            pair_pool(
                train,
                columns,
            ),
            eval_set=pair_pool(
                validation,
                columns,
            ),
            early_stopping_rounds=15,
        )

        return RankerScorer(
            model,
            columns,
        )
    else:
        raise ValueError("Неизвестный метод")


def train_models(
        train: Window,
        validation: Window
) -> tuple[dict[str, RankerScorer | ClassifierScorer], TuningReport]:

    selected: dict[str, RankerScorer | ClassifierScorer] = {}
    search: dict[str, SearchReport] = {}

    for name, grid in GRID.items():
        trials: list[TrialReport] = []
        best = -1.0

        for param in grid:
            model = fit_model(
                name,
                param,
                train,
                validation,
                FEATURES,
            )

            score = validation_ndcg(
                validation,
                model.scores(validation.candidates),
            )

            trials.append(
                {
                    "param": param,
                    "ndcg": score,
                    "trees": getattr(model.model, "tree_count_", None),
                }
            )

            if score > best:
                best = score
                selected[name] = model

        search[name] = {
            "parameter": "alpha" if name == "logistic" else "depth",
            "trials": trials,
            "best": max(
                trials,
                key=lambda row: row["ndcg"],
            ),
        }

    ranker = selected["ranker"]
    if not isinstance(ranker, RankerScorer):
        raise TypeError("Для важности признаков нужен CatBoostRanker")

    importance = ranker.model.get_feature_importance(
        pair_pool(
            validation,
            FEATURES,
        ),
        type=EFstrType.LossFunctionChange,
        thread_count=4,
    )

    if (
        not isinstance(importance, np.ndarray) or
        importance.shape != (
            len(FEATURES),
        )
    ):
        raise ValueError("Для каждого признака нужна одна оценка важности")

    depth = search["ranker"]["best"]["param"]

    ablations = {}

    for group, removed in GROUPS.items():
        remaining = [
            c
            for c in FEATURES
            if c not in removed
        ]

        reduced = fit_model(
            "ranker",
            depth,
            train,
            validation,
            remaining,
        )

        ablations[group] = validation_ndcg(
            validation,
            reduced.scores(validation.candidates),
        )

    return selected, {
        "search": search,
        "without_group_ndcg": ablations,
        "importance_loss_change": dict(
            zip(
                FEATURES,
                importance.tolist(),
            )
        ),
    }
