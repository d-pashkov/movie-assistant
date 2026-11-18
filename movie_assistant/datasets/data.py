import csv
import pandas as pd

from movie_assistant.datasets.catalog import extract_release_year
from movie_assistant.schemas import (
    MovieInfo,
    MovieRatings,
)


def read_movies_base(
        path: str
) -> list[MovieInfo]:

    movies_base: list[MovieInfo] = []

    with open(
        path,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            movie: MovieInfo = {
                "movie_id": int(row["movieId"]),
                "title": row["title"],
                "year": extract_release_year(row["title"]),
                "genres": []
                if row["genres"] == "(no genres listed)"
                else row["genres"].split("|"),
            }

            movies_base.append(movie)

    return movies_base


def read_ratings_base(
        path: str
) -> list[MovieRatings]:

    ratings_base: list[MovieRatings] = []

    with open(
        path,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            ratings_base.append(
                {
                    "movie_id": int(row["movieId"]),
                    "rating": float(row["rating"]),
                    "timestamp": int(row["timestamp"]),
                }
            )

    return ratings_base


def build_ratings_dataframe(
        ratings_base: list[MovieRatings]
) -> pd.DataFrame:

    columns = ["movie_id", "rating", "timestamp"]

    ratings_df = pd.DataFrame(
        ratings_base,
        columns=columns,
    )

    return ratings_df


def split_by_timestamp(
        ratings_base: list[MovieRatings],
        timestamp_splitter: int
) -> tuple[list[MovieRatings], list[MovieRatings]]:

    train_ratings_base: list[MovieRatings] = []
    test_ratings_base: list[MovieRatings] = []

    for rating in ratings_base:
        if rating["timestamp"] < timestamp_splitter:
            train_ratings_base.append(rating)
        else:
            test_ratings_base.append(rating)

    return train_ratings_base, test_ratings_base
