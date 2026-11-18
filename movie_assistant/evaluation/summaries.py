import pandas as pd
from typing import TypedDict


class MovieCatalogSummary(TypedDict):
    movie_count: int
    rated_movie_count: int
    unrated_movie_count: int
    rating_count_total: int


def summarize_movies_dataframe(
        movies_df: pd.DataFrame
) -> MovieCatalogSummary:

    total_movies = len(movies_df)
    counts = movies_df["movie_ratings_count"].to_numpy()

    rated_movies_count = (counts > 0).sum()
    unrated_movies_count = total_movies - rated_movies_count
    rating_count_total = counts.sum()

    summary: MovieCatalogSummary = {
        "movie_count": int(total_movies),
        "rated_movie_count": int(rated_movies_count),
        "unrated_movie_count": int(unrated_movies_count),
        "rating_count_total": int(rating_count_total),
    }

    return summary


def summarize_movies_by_genre(
        movies_df: pd.DataFrame
) -> pd.DataFrame:

    movies_exploded_by_genres = movies_df.explode("genres").groupby("genres")

    movie_count = movies_exploded_by_genres.size()
    rated_movie_count = movies_exploded_by_genres["movie_ratings_mean"].count()
    unrated_movie_count = movie_count - rated_movie_count
    rating_count_total = movies_exploded_by_genres["movie_ratings_count"].sum()

    genres_summary = pd.DataFrame(
        {
            "movie_count": movie_count,
            "rated_movie_count": rated_movie_count,
            "unrated_movie_count": unrated_movie_count,
            "rating_count_total": rating_count_total,
        }
    ).reset_index()

    return genres_summary


def summarize_movies_by_year(
        movies_df: pd.DataFrame
) -> pd.DataFrame:

    movies_grouped_by_year = movies_df.groupby(
        "year",
        sort=True,
    )

    summary_by_year = pd.DataFrame(
        {
            "movie_count": movies_grouped_by_year.size(),
        }
    ).reset_index()

    return summary_by_year
