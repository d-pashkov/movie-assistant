from collections.abc import Iterable
from datetime import date
from movie_assistant.schemas import (
    MovieLink,
    MovieIdIndex,
    MovieLensId,
    TmdbId,
)


def build_movie_id_index(
        links: Iterable[MovieLink]
) -> MovieIdIndex:

    movie_id_by_tmdb_id: dict[TmdbId, MovieLensId] = {}
    conflicting_tmdb_ids: set[TmdbId] = set()

    for movie_id, tmdb_id in links:
        if tmdb_id is None or tmdb_id in conflicting_tmdb_ids:
            continue

        if tmdb_id not in movie_id_by_tmdb_id:
            movie_id_by_tmdb_id[tmdb_id] = movie_id

        else:
            if movie_id_by_tmdb_id[tmdb_id] != movie_id:
                movie_id_by_tmdb_id.pop(tmdb_id)
                conflicting_tmdb_ids.add(tmdb_id)

    return MovieIdIndex(
        movie_id_by_tmdb_id,
        conflicting_tmdb_ids,
    )


def select_available_movies(
        release_dates: dict[int, date | None],
        movie_id_index: MovieIdIndex,
        *,
        snapshot_date: date,
        as_of: date
) -> dict[int, int | None]:

    if snapshot_date > as_of:
        raise ValueError("Дата снимка не может быть позже даты запроса")

    available_movies: dict[int, int | None] = {}

    for key, release_date in release_dates.items():
        tmdb_id = TmdbId(key)

        if (
            release_date is None or
            release_date > as_of or
            tmdb_id in movie_id_index.conflicting_tmdb_ids
        ):
            continue

        available_movies[tmdb_id] = movie_id_index.movie_id_by_tmdb_id.get(
            tmdb_id
        )

    return available_movies
