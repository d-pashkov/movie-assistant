"""одни кандидаты для классификатора, парного и списочного ранжирования"""

from argparse import ArgumentParser
from importlib.util import find_spec
import json
from pathlib import Path

import duckdb

from movie_assistant import ROOT
from movie_assistant.datasets.data import read_movies_base
from movie_assistant.datasets.ranking import (
    build_window,
    load_ratings,
)
from movie_assistant.evaluation.list_metrics import list_metrics
from movie_assistant.evaluation.ranking import summarize_window
from movie_assistant.models.reranking import (
    FEATURES,
    ScoringModel,
    fit_model,
    validation_ndcg,
)


def run(
        folder: Path,
        output: Path,
        neural: bool = False
) -> dict:

    if neural and find_spec("torch") is None:
        raise ImportError(
            "Установите PyTorch командой uv sync --locked --extra neural"
        )

    genres = {
        movie["movie_id"]: set(movie["genres"])
        for movie in read_movies_base(str(folder / "movies.csv"))
    }

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    models: dict[str, ScoringModel] = {}
    validation_scores = {}
    years = {}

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

        for name in ("catboost", "ranker", "listwise"):
            fitted = fit_model(
                name,
                6,
                train,
                validation,
                FEATURES,
            )

            models[name] = fitted

            validation_scores[name] = {
                "ndcg": validation_ndcg(
                    validation,
                    fitted.scores(validation.candidates),
                ),
                "trees": getattr(fitted.model, "tree_count_", None),
            }

        if neural:
            from movie_assistant.models.neural import (
                fit_neural,
                load_neural,
            )

            network = fit_neural(
                train,
                validation,
            )

            path = output / "neural.pt"
            network.save(path)
            models["neural"] = load_neural(path)

            validation_scores["neural"] = {
                "ndcg": network.best_ndcg,
                "epoch": network.best_epoch,
            }

        del train, validation

        for year in (2020, 2021, 2022):
            window = build_window(
                db,
                folder,
                year=year,
                sample=600,
            )

            summary, reports = summarize_window(
                window,
                models,
            )

            group = summary["groups"]["all"]

            years[str(year)] = {
                "users": group["users"],
                "with_targets": group["with_targets"],
                "retrieved_users": summary["retrieved_users"],
                "methods": {
                    name: {
                        **group["methods"][name],
                        **list_metrics(
                            window,
                            report,
                            genres,
                        ),
                    }
                    for name, report in reports.items()
                },
            }

            print(
                year,
                "NDCG@5",
                {
                    name: group["methods"][name]["ndcg"]
                    for name in models
                },
                flush=True,
            )

    result = {
        "train_year": 2018,
        "validation_year": 2019,
        "depth": 6,
        "top_k": 5,
        "validation": validation_scores,
        "tests": years,
    }

    filename = "with_neural.json" if neural else "summary.json"

    (output / filename).write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)

    parser.add_argument(
        "--neural",
        action="store_true",
        help="включить модель PyTorch",
    )

    options = parser.parse_args()

    run(
        ROOT / "data",
        ROOT / "results/comparison",
        options.neural,
    )
