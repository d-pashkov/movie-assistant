"""подбор параметров CatBoost и оценка влияния числа зрителей и деревьев"""

from itertools import product
from random import Random
from time import perf_counter
from typing import TypedDict

from catboost import (
    CatBoostRanker,
    Pool,
)
import numpy as np
import optuna

from movie_assistant.datasets.ranking import Window
from movie_assistant.evaluation.ranking import (
    CohortReport,
    cohort,
)
from movie_assistant.models.reranking import (
    FEATURES,
    pair_pool,
    validation_ndcg,
)


SEED = 42
DEPTHS = (4, 5, 6, 7, 8)
RATES = (0.03, 0.05, 0.08, 0.10, 0.13)
PENALTIES = (1, 3, 5, 7, 9)

GRID = list(
    product(
        DEPTHS[::2],
        RATES[::2],
        PENALTIES[::4],
    )
)

Settings = tuple[int, float, int]


class Trial(TypedDict):
    depth: int
    learning_rate: float
    l2_leaf_reg: int
    trees: int
    ndcg: float
    seconds: float


class LearningPoint(TypedDict):
    users: int
    with_targets: int
    pair_users: int
    train_ndcg: float
    validation_ndcg: float
    seconds: float


class TreePoint(TypedDict):
    trees: int
    train_ndcg: float
    validation_ndcg: float


class StudyReport(TypedDict):
    seed: int
    train_year: int
    validation_year: int
    train: CohortReport
    validation: CohortReport
    baseline: Trial
    search: dict[str, list[Trial]]
    selected: Trial
    learning_curve: list[LearningPoint]
    tree_curve: list[TreePoint]


def subset(
        window: Window,
        users: list[int]
) -> Window:
    """берём все строки выбранных зрителей, сохраняя порядок строк и замеров"""

    selected = set(users)
    if (
        not selected or
        len(selected) != len(users) or
        not selected <= window.targets.keys()
    ):
        raise ValueError("Нужны разные зрители из обучающей выборки")

    return Window(
        year=window.year,
        candidates=window.candidates.loc[
            window.candidates.uid.isin(selected)
        ].copy(),
        targets={
            uid: targets
            for uid, targets in window.targets.items()
            if uid in selected
        },
        liked_counts={
            uid: count
            for uid, count in window.liked_counts.items()
            if uid in selected
        },
        catalog=window.catalog,
        generation_ms=[
            ms
            for uid, ms in zip(
                window.liked_counts,
                window.generation_ms,
            )
            if uid in selected
        ],
        preparation_s=window.preparation_s,
    )


def _ranker(
        settings: Settings,
        trees: int
) -> CatBoostRanker:

    depth, rate, penalty = settings

    return CatBoostRanker(
        loss_function="PairLogit",
        eval_metric="NDCG:top=5",
        depth=depth,
        learning_rate=rate,
        l2_leaf_reg=penalty,
        iterations=trees,
        # по умолчанию число шагов оценки листьев зависит от числа деревьев
        leaf_estimation_iterations=1,
        random_seed=SEED,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )


def _score(
        model: CatBoostRanker,
        window: Window,
        trees: int = 0
) -> float:

    # в знаменатель NDCG входят и цели, потерянные при отборе кандидатов
    scores = model.predict(
        window.candidates[FEATURES],
        ntree_end=trees,
        thread_count=2,
    )

    return validation_ndcg(
        window,
        np.asarray(scores),
    )


def _search(
        train_pool: Pool,
        valid_pool: Pool,
        validation: Window
) -> tuple[Trial, dict[str, list[Trial]]]:

    def evaluate(
            settings: Settings
    ) -> Trial:

        started = perf_counter()

        model = _ranker(
            settings,
            trees=140,
        )

        model.fit(
            train_pool,
            eval_set=valid_pool,
            early_stopping_rounds=15,
        )

        score = _score(
            model,
            validation,
        )

        trees = model.tree_count_
        if trees is None:
            raise RuntimeError("У обученной модели отсутствует число деревьев")

        return {
            "depth": settings[0],
            "learning_rate": settings[1],
            "l2_leaf_reg": settings[2],
            "trees": int(trees),
            "ndcg": score,
            "seconds": perf_counter() - started,
        }

    baseline = evaluate((6, 0.08, 5))

    space = list(
        product(
            DEPTHS,
            RATES,
            PENALTIES,
        )
    )

    random_settings = Random(SEED).sample(
        space,
        len(GRID),
    )

    results: dict[str, list[Trial]] = {
        "grid": [
            evaluate(params)
            for params in GRID
        ],
        "random": [
            evaluate(params)
            for params in random_settings
        ],
        "optuna": [],
    }

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=SEED,
            n_startup_trials=5,
        ),
    )

    for _ in GRID:
        trial = study.ask()

        params = (
            trial.suggest_int(
                "depth",
                DEPTHS[0],
                DEPTHS[-1],
            ),
            trial.suggest_categorical(
                "learning_rate",
                RATES,
            ),
            trial.suggest_int(
                "l2_leaf_reg",
                PENALTIES[0],
                PENALTIES[-1],
                step=2,
            ),
        )

        result = evaluate(params)

        study.tell(
            trial,
            result["ndcg"],
        )

        results["optuna"].append(result)

    return baseline, results


def _learning_curve(
        train: Window,
        validation: Window,
        settings: Settings,
        trees: int
) -> list[LearningPoint]:

    users = sorted(train.targets)
    Random(SEED).shuffle(users)

    points: list[LearningPoint] = []

    for size in sorted(
        {
            min(n, len(users))
            for n in (100, 300, 600, len(users))
        }
    ):
        part = subset(
            train,
            users[:size],
        )

        pool = pair_pool(
            part,
            FEATURES,
        )

        model = _ranker(
            settings,
            trees,
        )

        started = perf_counter()
        model.fit(pool)
        seconds = perf_counter() - started

        points.append(
            {
                "users": size,
                "pair_users": len(np.unique(pool.get_group_id_hash())),
                "with_targets": sum(
                    map(
                        bool,
                        part.targets.values(),
                    )
                ),
                "train_ndcg": _score(
                    model,
                    part,
                ),
                "validation_ndcg": _score(
                    model,
                    validation,
                ),
                "seconds": seconds,
            }
        )

    return points


def _tree_curve(
        train_pool: Pool,
        train: Window,
        validation: Window,
        settings: Settings,
        trees: int
) -> list[TreePoint]:

    # обучаем модель один раз и оцениваем её по первым n деревьям
    model = _ranker(
        settings,
        trees=300,
    )

    model.fit(train_pool)

    checkpoints = sorted({1, trees, *range(10, 301, 10)})

    return [
        {
            "trees": count,
            "train_ndcg": _score(
                model,
                train,
                count,
            ),
            "validation_ndcg": _score(
                model,
                validation,
                count,
            ),
        }
        for count in checkpoints
    ]


def run_study(
        train: Window,
        validation: Window
) -> StudyReport:

    if train.year >= validation.year:
        raise ValueError("Обучение должно предшествовать валидации")

    train_pool = pair_pool(
        train,
        FEATURES,
    )

    valid_pool = pair_pool(
        validation,
        FEATURES,
    )

    baseline, search = _search(
        train_pool,
        valid_pool,
        validation,
    )

    # для обеих кривых обучаем модели заново с параметрами лучшего запуска
    selected = max(
        (
            trial
            for trials in search.values()
            for trial in trials
        ),
        key=lambda trial: trial["ndcg"],
    )

    settings = (
        selected["depth"],
        selected["learning_rate"],
        selected["l2_leaf_reg"],
    )

    trees = selected["trees"]

    return {
        "seed": SEED,
        "train_year": train.year,
        "validation_year": validation.year,
        "train": cohort(train),
        "validation": cohort(validation),
        "baseline": baseline,
        "search": search,
        "selected": selected,
        "learning_curve": _learning_curve(
            train,
            validation,
            settings,
            trees,
        ),
        "tree_curve": _tree_curve(
            train_pool,
            train,
            validation,
            settings,
            trees,
        ),
    }
