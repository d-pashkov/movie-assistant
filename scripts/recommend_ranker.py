"""подбор фильмов на начало выбранного года с помощью сохранённой модели"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import duckdb
from catboost import CatBoostRanker

from movie_assistant import ROOT
from movie_assistant.datasets.data import read_movies_base
from movie_assistant.datasets.ranking import personal_candidates
from movie_assistant.datasets.ranking_cache import (
    cache_path,
    load_year,
)
from movie_assistant.schemas import MovieInfo
from movie_assistant.models.reranking import (
    FEATURES,
    RankerScorer,
    top_five,
)


class RankedMovie(MovieInfo):
    rank_score: float


class RecommendationResult(TypedDict):
    year: int
    candidates: int
    elapsed_s: float
    recommendations: list[RankedMovie]


def recommend(
        folder: Path,
        model_path: Path,
        year: int,
        user_id: int,
        excluded: set[int],
        required: set[str],
        forbidden: set[str],
        min_year: int,
        max_year: int
) -> RecommendationResult:

    if year not in (2020, 2021, 2022) or min_year > max_year:
        raise ValueError("Проверьте год среза и границы фильтра")

    if not model_path.is_file():
        raise ValueError(
            "Сначала запустите python -m scripts.ranking_experiment"
        )

    started = perf_counter()

    model = CatBoostRanker()
    model.load_model(str(model_path))

    ranker = RankerScorer(
        model,
        FEATURES,
    )

    movies = {
        m["movie_id"]: m
        for m in read_movies_base(str(folder / "movies.csv"))
    }

    blocked = set(excluded)

    for mid, movie in movies.items():
        genres = set(movie["genres"])
        release = movie["year"]

        if (
            release is None or
            not min_year <= release <= max_year or
            not required <= genres or
            forbidden & genres
        ):
            blocked.add(mid)

    data, _ = load_year(
        folder,
        year,
    )

    frame = personal_candidates(
        data,
        user_id,
        blocked,
    )

    if frame.empty:
        return {
            "year": year,
            "candidates": 0,
            "elapsed_s": perf_counter() - started,
            "recommendations": [],
        }

    scores = ranker.scores(frame)

    top = top_five(
        frame,
        scores,
        blocked,
    )

    by_id = dict(
        zip(
            frame.mid,
            scores.tolist(),
        )
    )

    return {
        "year": year,
        "candidates": len(frame),
        "elapsed_s": perf_counter() - started,
        "recommendations": [
            {
                **movies[mid],
                "rank_score": by_id[mid],
            }
            for mid in top
        ],
    }


def main() -> None:

    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)

    action.add_argument(
        "--user-id",
        type=int,
    )

    action.add_argument(
        "--prepare",
        action="store_true",
        help="Подготовить общий срез без персональной выдачи",
    )

    parser.add_argument(
        "--year",
        type=int,
        choices=[2020, 2021, 2022],
        default=2022,
    )

    parser.add_argument(
        "--exclude",
        type=int,
        nargs="*",
        default=[],
    )

    parser.add_argument(
        "--genre",
        action="append",
        default=[],
    )

    parser.add_argument(
        "--without-genre",
        action="append",
        default=[],
    )

    parser.add_argument(
        "--min-year",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max-year",
        type=int,
        default=9999,
    )

    args = parser.parse_args()

    try:
        if args.prepare:
            started = perf_counter()
            folder = ROOT / "data"

            _, hit = load_year(
                folder,
                args.year,
            )

            print(
                json.dumps(
                    {
                        "year": args.year,
                        "cache_hit": hit,
                        "cache_bytes": cache_path(
                            folder,
                            args.year,
                        )
                        .stat()
                        .st_size,
                        "elapsed_s": perf_counter() - started,
                    }
                )
            )

            return

        result = recommend(
            folder=ROOT / "data",
            model_path=ROOT / "results/ranking/ranker.cbm",
            year=args.year,
            user_id=args.user_id,
            excluded=set(args.exclude),
            required=set(args.genre),
            forbidden=set(args.without_genre),
            min_year=args.min_year,
            max_year=args.max_year,
        )
    except (ValueError, OSError, duckdb.Error) as error:
        parser.error(str(error))

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
