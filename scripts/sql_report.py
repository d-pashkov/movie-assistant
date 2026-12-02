"""сравнение результатов и скорости работы pandas и DuckDB на MovieLens 32M"""

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import (
    Any,
    cast,
)

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(ROOT),
    )

DEFAULT_DATA = ROOT / "data"
OUTPUT = ROOT / "results/sql/summary.json"


def _rss_bytes() -> int | None:

    if sys.platform == "win32":
        return None  # в Windows недоступна функция resource.getrusage

    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return int(value if sys.platform == "darwin" else value * 1024)


def _pandas_aggregate(
        path: str,
        chunksize: int
) -> list[dict[str, Any]]:

    partials = []

    for frame in pd.read_csv(
        path,
        usecols=["movieId", "rating"],
        chunksize=chunksize,
        dtype={
            "movieId": "float64",
            "rating": "float64",
        },
    ):
        frame = frame.dropna(subset=["movieId", "rating"])

        grouped = frame.groupby(
            "movieId",
            sort=False,
        )["rating"].agg(["count", "sum"])

        partials.append(grouped)

    if not partials:
        return []

    totals = cast(
        pd.DataFrame,
        pd.concat(partials)
        .groupby(
            level=0,
            sort=True,
        )
        .sum(),
    )

    totals.index.name = "movie_id"
    totals = totals.reset_index()

    totals["rating_count"] = totals["count"].astype("int64")
    totals["mean_rating"] = totals["sum"] / totals["count"]

    result = totals.rename(columns={"sum": "rating_sum"})[
        ["movie_id", "rating_count", "rating_sum", "mean_rating"]
    ]

    return cast(pd.DataFrame, result).to_dict("records")


def _worker(
        engine: str,
        path: str,
        chunksize: int
) -> dict[str, Any]:

    started = time.perf_counter()

    if engine == "pandas":
        rows = _pandas_aggregate(
            path,
            chunksize,
        )
    else:
        import duckdb

        con = duckdb.connect()

        try:
            rows = (
                con.execute(
                    """
                        SELECT
                            TRY_CAST(movieId AS BIGINT) AS movie_id,
                            COUNT(*) AS rating_count,
                            SUM(TRY_CAST(rating AS DOUBLE)) AS rating_sum,
                            AVG(TRY_CAST(rating AS DOUBLE)) AS mean_rating
                        FROM read_csv(?, header=true, nullstr='')
                        WHERE TRY_CAST(movieId AS BIGINT) IS NOT NULL
                            AND TRY_CAST(rating AS DOUBLE) IS NOT NULL
                        GROUP BY movie_id
                        ORDER BY movie_id
                    """,
                    [path],
                )
                .fetchdf()
                .to_dict("records")
            )
        finally:
            con.close()

    return {
        "engine": engine,
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_bytes": _rss_bytes(),
        "movie_count": len(rows),
        "rows": rows,
    }


def benchmark(
        path: str,
        chunksize: int
) -> dict[str, Any]:

    results = []

    for engine in ("pandas", "duckdb"):
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                engine,
                "--ratings",
                path,
                "--chunksize",
                str(chunksize),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        results.append(json.loads(completed.stdout))

    pandas_rows, duckdb_rows = (
        result.pop("rows")
        for result in results
    )

    equal = len(pandas_rows) == len(duckdb_rows) and all(
        left["movie_id"] == right["movie_id"]
        and left["rating_count"] == right["rating_count"]
        and math.isclose(
            left["rating_sum"],
            right["rating_sum"],
            rel_tol=1e-12,
            abs_tol=1e-9,
        )
        and math.isclose(
            left["mean_rating"],
            right["mean_rating"],
            rel_tol=1e-12,
            abs_tol=1e-9,
        )
        for left, right in zip(
            pandas_rows,
            duckdb_rows,
        )
    )

    import duckdb

    return {
        "aggregation": "movie_id -> rating_count, rating_sum, mean_rating",
        "chunksize": chunksize,
        "results_match": equal,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "duckdb": duckdb.__version__,
        },
        "measurement_notes": (
            "One run per isolated process; wall time includes reading and "
            "aggregation; peak RSS includes interpreter and imported "
            "libraries; OS file cache is uncontrolled."
        ),
        "processes": results,
    }


def build_report(
        ratings: str,
        movies: str,
        cutoff: int,
        chunksize: int
) -> dict[str, Any]:

    from movie_assistant.datasets.analytics import run_query

    popularity = run_query(
        "popularity",
        ratings,
    )[:10]

    genres = run_query(
        "genre_top10",
        ratings,
        movies_path=movies,
        min_ratings=100,
    )

    monthly = run_query(
        "monthly",
        ratings,
    )

    latest = run_query(
        "latest_by_user",
        ratings,
    )

    benchmark_result = benchmark(
        ratings,
        chunksize,
    )

    if not benchmark_result["results_match"]:
        raise RuntimeError("Pandas and DuckDB aggregate results differ")

    features = run_query(
        "cutoff_features",
        ratings,
        cutoff=cutoff,
    )

    return {
        "dataset": "MovieLens 32M",
        "cutoff_unix_seconds_exclusive": cutoff,
        "privacy": "No user identifiers or user-level outputs are included.",
        "popular_movies_top10": popularity,
        "genre_top10_min_ratings": 100,
        "genre_top10": genres,
        "monthly_activity_utc": monthly,
        "latest_ratings_by_user_count": len(latest),
        "cutoff_feature_entity_counts": {
            "user": sum(
                1
                for row in features
                if row["entity_type"] == "user"
            ),
            "movie": sum(
                1
                for row in features
                if row["entity_type"] == "movie"
            ),
        },
        "benchmark": benchmark_result,
    }


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ratings",
        default=str(DEFAULT_DATA / "ratings.csv"),
    )

    parser.add_argument(
        "--movies",
        default=str(DEFAULT_DATA / "movies.csv"),
    )

    parser.add_argument(
        "--cutoff",
        type=int,
        default=1577836800,
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=500_000,
    )

    parser.add_argument(
        "--output",
        default=str(OUTPUT),
    )

    parser.add_argument(
        "--worker",
        choices=["pandas", "duckdb"],
    )

    args = parser.parse_args()

    if args.worker:
        print(
            json.dumps(
                _worker(
                    args.worker,
                    args.ratings,
                    args.chunksize,
                )
            )
        )

        return

    report = build_report(
        args.ratings,
        args.movies,
        args.cutoff,
        args.chunksize,
    )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved {output}")


if __name__ == "__main__":
    main()
