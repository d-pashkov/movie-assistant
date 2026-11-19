from typing import Optional

import numpy as np
import pandas as pd

from movie_assistant.schemas import (
    MovieInfo,
    MovieWithRatings,
    StatsByMovie,
)


ScoredMovie = tuple[float, MovieWithRatings]


def extract_release_year(
        title: str
) -> Optional[int]:

    if len(title) < 6 or title[-6] != "(" or title[-1] != ")":
        return None

    year = title[-5:-1]

    if year.isascii() and year.isdigit():
        return int(year)

    return None


def merge_movies_with_ratings(
        movies_base: list[MovieInfo],
        stats_by_movies: dict[int, StatsByMovie]
) -> list[MovieWithRatings]:

    merged_base: list[MovieWithRatings] = []

    for movie in movies_base:
        movie_stats = stats_by_movies.get(movie["movie_id"])

        if movie_stats is None:
            rating_count, mean_rating = 0, None
        else:
            rating_count = movie_stats["movie_ratings_count"]
            mean_rating = movie_stats["movie_ratings_mean"]

        merged_base.append(
            {
                "movie_id": movie["movie_id"],
                "title": movie["title"],
                "year": movie["year"],
                "genres": movie["genres"],
                "movie_ratings_count": rating_count,
                "movie_ratings_mean": mean_rating,
            }
        )

    return merged_base


def filter_genres(
        movies_base: list[MovieInfo],
        genre_filter: str
) -> list[MovieInfo]:

    filtered_movies = []

    for movie in movies_base:
        if genre_filter in movie["genres"]:
            filtered_movies.append(movie)

    return filtered_movies


def build_movies_dataframe(
        movies_with_ratings: list[MovieWithRatings]
) -> pd.DataFrame:

    columns = [
        "movie_id",
        "title",
        "year",
        "genres",
        "movie_ratings_count",
        "movie_ratings_mean",
    ]

    return pd.DataFrame(
        movies_with_ratings,
        columns=columns,
    )


def get_top_rated_movies(
        movies_with_ratings: list[MovieWithRatings],
        min_rating_count: int,
        limit: int
) -> list[MovieWithRatings]:

    if limit <= 0:
        return []

    candidates: list[ScoredMovie] = []
    batch_size = max(256, 2 * limit)

    for movie in movies_with_ratings:
        mean_rating = movie["movie_ratings_mean"]

        if (
            mean_rating is None or
            movie["movie_ratings_count"] < min_rating_count
        ):
            continue

        candidates.append((mean_rating, movie))

        if len(candidates) == batch_size:
            candidates = _keep_top_rated_movies(
                candidates,
                limit,
            )

    if len(candidates) > limit:
        candidates = _keep_top_rated_movies(
            candidates,
            limit,
        )

    candidates.sort(
        key=lambda candidate: candidate[0],
        reverse=True,
    )

    return [movie for _, movie in candidates]


def _keep_top_rated_movies(
        candidates: list[ScoredMovie],
        limit: int
) -> list[ScoredMovie]:

    scores = np.fromiter(
        (score for score, _ in candidates),
        dtype=float,
        count=len(candidates),
    )

    cutoff_index = len(candidates) - limit
    scores.partition(cutoff_index)
    cutoff_score = scores[cutoff_index]

    remaining_ties = limit - np.count_nonzero(scores > cutoff_score)

    selected = []

    for candidate in candidates:
        score = candidate[0]

        if score > cutoff_score:
            selected.append(candidate)
        elif score == cutoff_score and remaining_ties > 0:
            selected.append(candidate)
            remaining_ties -= 1

    return selected
