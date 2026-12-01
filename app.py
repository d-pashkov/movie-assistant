"""поиск по названию и подбор до пяти фильмов для зрителя или компании"""

from argparse import (
    ArgumentParser,
    ArgumentTypeError,
)
import json
from pathlib import Path

from movie_assistant import ROOT
from movie_assistant.schemas import MovieInfo
from movie_assistant.selection import (
    Library,
    load_library,
)


def parse_member(
        value: str
) -> dict:

    try:
        fields = json.loads(value)
    except (ValueError, RecursionError) as error:
        raise ArgumentTypeError("Проверьте JSON профиля") from error

    if not isinstance(fields, dict):
        raise ArgumentTypeError("Профиль должен быть объектом JSON")

    return {
        "liked": [],
        "excluded": [],
        "genres": [],
        "blocked_genres": [],
        "min_year": None,
        "max_year": None,
        **fields,
    }


def search(
        library: Library,
        query: str
) -> list[MovieInfo]:

    query = query.strip().casefold()

    matches = []

    for position in library.catalog.order:
        movie = library.movies[library.catalog.ids[position]]

        if query in movie["title"].casefold():
            matches.append(movie)

            if len(matches) == 40:
                break

    return matches


def main() -> None:

    parser = ArgumentParser(
        description=__doc__,
        epilog="""Пример: python app.py --member '{"liked":[862,8844]}'""",
    )

    action = parser.add_mutually_exclusive_group()

    action.add_argument(
        "--search",
        metavar="ТЕКСТ",
        help="найти до 40 фильмов по части названия",
    )

    action.add_argument(
        "--member",
        type=parse_member,
        action="append",
        metavar="JSON",
        help=(
            "профиль зрителя, повторите для каждого из 1–8 участников. "
            "Поля: liked, excluded, genres, blocked_genres, min_year, max_year"
        ),
    )

    parser.add_argument(
        "--rule",
        choices=("mean", "maximin"),
        default="mean",
        help="среднее (по умолчанию) или минимум личных баллов",
    )

    parser.add_argument(
        "--movielens",
        action="store_true",
        help="использовать локальные данные MovieLens 32M",
    )

    parser.add_argument(
        "--tmdb",
        type=Path,
        help="локальный снимок каталога TMDB",
    )

    args = parser.parse_args()

    try:
        library = load_library(
            folder=ROOT / "data" if args.movielens else None,
            cache=args.tmdb,
        )

        if args.search is not None:
            result = search(
                library,
                args.search,
            )
        else:
            result = library.recommend(
                members=args.member or [parse_member("{}")],
                rule=args.rule,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
