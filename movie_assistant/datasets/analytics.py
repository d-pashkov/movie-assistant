"""запросы DuckDB для анализа оценок MovieLens"""

from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"

QUERIES = {
    "popularity": "movie_popularity.sql",
    "genre_top10": "top_movies_by_genre.sql",
    "monthly": "monthly_activity.sql",
    "cutoff_features": "cutoff_features.sql",
    "latest_by_user": "latest_rating_by_user.sql",
}


def run_query(
        name: str,
        ratings_path: str,
        *,
        movies_path: str = "",
        cutoff: int = 0,
        min_ratings: int = 100
) -> list[dict[str, Any]]:
    """в cutoff_features берём оценки строго до cutoff (секунды Unix)"""

    if name not in QUERIES:
        raise ValueError(f"Unknown analytics query: {name}")

    connection = duckdb.connect()

    try:
        connection.execute("SET TimeZone = 'UTC'")

        sql = (SQL_DIR / QUERIES[name]).read_text(encoding="utf-8")

        if name == "genre_top10":
            if not movies_path:
                raise ValueError("Для разбивки по жанрам нужен movies.csv")

            params: list[Any] = [ratings_path, movies_path, min_ratings]
        elif name == "cutoff_features":
            params = [ratings_path, cutoff]
        else:
            params = [ratings_path]

        return (
            connection.execute(
                sql,
                params,
            )
            .fetchdf()
            .to_dict("records")
        )
    finally:
        connection.close()
