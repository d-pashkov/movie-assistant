import csv
import heapq
from argparse import ArgumentParser
from datetime import (
    UTC,
    date,
    datetime,
    time,
    timedelta,
)

from movie_assistant import ROOT
from movie_assistant.datasets.catalog_matching import (
    build_movie_id_index,
    select_available_movies,
)
from movie_assistant.datasets.content_data import (
    ContentIndex,
    build_content_index,
)
from movie_assistant.models.content_recommendations import (
    build_content_profile,
    score_content_candidates,
)
from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    read_movies_base,
)
from movie_assistant.schemas import (
    MovieLink,
    MovieLensId,
    TmdbId,
)
from movie_assistant.datasets.user_history import collect_user_history

DATA = ROOT / "data"

DAY = date(
    2026,
    12,
    8,
)

NEW_MOVIE = 2000001

SAMPLE_RATINGS = {
    1: 5.0,
    2: 5.0,
    11: 3.0,
}


def prepare_example(
        verify_history: bool = False
) -> tuple[ContentIndex, set[int], set[int]]:

    with open(
        DATA / "links.csv",
        encoding="utf-8",
        newline="",
    ) as file:
        links = (
            MovieLink(
                MovieLensId(int(row["movieId"])),
                TmdbId(int(row["tmdbId"])) if row["tmdbId"] else None,
            )
            for row in csv.DictReader(file)
        )

        movie_id_index = build_movie_id_index(links)

    descriptions = {
        862: "игрушки дружба приключение",
        8844: "игра джунгли приключение",
        9087: "президент выборы",
        45325: "",
        949: "банк ограбление",
        15602: "соседи спор",
        NEW_MOVIE: "дружба игра приключение",
        2000002: "",
        2000003: "игра дружба",
        132641: "дружба",
    }

    dates: dict[int, date | None] = {key: DAY for key in descriptions}
    dates[2000003] = DAY + timedelta(days=1)

    available = select_available_movies(
        dates,
        movie_id_index,
        snapshot_date=DAY,
        as_of=DAY,
    )

    movie_ids = {
        movie_id
        for movie_id in available.values()
        if movie_id is not None
    }

    genres = {
        movie["movie_id"]: movie["genres"]
        for movie in read_movies_base(str(DATA / "movies.csv"))
        if movie["movie_id"] in movie_ids
    }

    genres_by_movie = {
        tmdb_id: genres[movie_id] if movie_id is not None else []
        for tmdb_id, movie_id in available.items()
    }

    genres_by_movie[NEW_MOVIE] = ["Adventure", "Children", "Fantasy"]

    index = build_content_index(
        genres_by_movie,
        descriptions,
    )

    rated_ids = set(SAMPLE_RATINGS)

    liked_ids = {
        movie_id
        for movie_id, rating in SAMPLE_RATINGS.items()
        if rating >= RATING_THRESHOLD
    }

    if verify_history:
        cutoff = datetime.combine(
            DAY + timedelta(days=1),
            time.min,
            tzinfo=UTC,
        )

        history = collect_user_history(
            str(DATA / "ratings.csv"),
            batch_size=262_144,
            user_ids={62},
            timestamp_cutoff=int(cutoff.timestamp()),
        )[62]

        actual = [
            (event["movie_id"], event["rating"])
            for event in history["ratings"]
            if event["movie_id"] in movie_ids
        ]

        if (
            len(actual) != len(SAMPLE_RATINGS) or
            dict(actual) != SAMPLE_RATINGS
        ):
            raise ValueError("История в CSV отличается от учебной выборки")

    rated = {
        key
        for key, value in available.items()
        if value in rated_ids
    }

    liked = {
        key
        for key, value in available.items()
        if value in liked_ids
    }

    return index, liked, rated


def main() -> None:

    parser = ArgumentParser()

    parser.add_argument(
        "step",
        choices=("data", "profile", "scores"),
    )

    parser.add_argument(
        "--verify-history",
        action="store_true",
    )

    args = parser.parse_args()

    index, liked, rated = prepare_example(args.verify_history)

    print(
        len(index.vectors_by_movie),
        len(index.movies_by_feature),
    )

    print(
        sorted(liked),
        sorted(rated),
    )

    if args.step == "data":
        return

    profile = build_content_profile(
        liked,
        index,
    )

    print({
        name: round(weight, 6)
        for name, weight in sorted(profile.items())
    })

    if args.step == "profile":
        return

    scores = score_content_candidates(
        profile,
        rated,
        index,
    )

    top = heapq.nsmallest(
        3,
        scores,
        key=lambda key: (-scores[key], key),
    )

    for tmdb_id in top:
        print(
            tmdb_id,
            round(scores[tmdb_id], 6),
        )

    if top:
        vector = index.vectors_by_movie[top[0]]

        contributions = {
            name: weight * profile[name]
            for name, weight in vector.items()
            if name in profile
        }

        print(
            {
                name: round(value, 6)
                for name, value in sorted(contributions.items())
            }
        )


if __name__ == "__main__":
    main()
