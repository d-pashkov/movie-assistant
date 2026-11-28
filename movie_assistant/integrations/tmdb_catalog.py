"""загрузка и чтение снимков каталога TMDB по датам

если в update_catalog не передали token, берём его из TMDB_TOKEN

по умолчанию загружаем до пяти страниц discover (до 100 фильмов)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import (
    date,
    datetime,
    timezone,
)
from pathlib import Path
from typing import Any
from urllib.error import (
    HTTPError,
    URLError,
)
from urllib.parse import urlencode
from urllib.request import (
    Request,
    urlopen,
)


API_ROOT = "https://api.themoviedb.org/3"
DEFAULT_CACHE_PATH = Path("data/tmdb_catalog")
DEFAULT_MAX_PAGES = 5
MAX_API_PAGES = 500
REQUEST_TIMEOUT_SECONDS = 30
SCHEMA_VERSION = 1


@dataclass(
    frozen=True,
    slots=True,
)
class MovieCard:
    title: str
    genres: list[str]
    overview: str
    release_date: date


class CatalogError(ValueError):
    """ошибка доступа к TMDB, обработки ответа или чтения кеша"""


def _request_json(
        url: str,
        token: str
) -> dict[str, Any]:

    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "MovieAssistant/0.1",
        },
    )

    # при перенаправлении urllib не копирует этот заголовок,
    # поэтому токен не попадёт на другой сервер
    request.add_unredirected_header(
        "Authorization",
        f"Bearer {token}",
    )

    try:
        with urlopen(
            request,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as response:
            if response.status != 200:
                raise CatalogError(f"TMDB returned HTTP {response.status}")

            payload: Any = json.loads(response.read())
    except HTTPError as error:
        raise CatalogError(f"TMDB returned HTTP {error.code}") from None
    except URLError as error:
        raise CatalogError(f"Could not reach TMDB: {error.reason}") from None
    except TimeoutError:
        raise CatalogError("TMDB request timed out") from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise CatalogError("TMDB returned invalid JSON") from None

    if not isinstance(payload, dict):
        raise CatalogError("TMDB response must be a JSON object")

    return payload


def _get_genres(
        token: str
) -> dict[int, str]:

    payload = _request_json(
        f"{API_ROOT}/genre/movie/list?language=en",
        token,
    )

    genres = payload.get("genres")

    if not isinstance(genres, list):
        raise CatalogError("TMDB genre response has no genres list")

    result: dict[int, str] = {}

    for genre in genres:
        if not isinstance(genre, dict):
            raise CatalogError("TMDB genre entry must be an object")

        genre_id = genre.get("id")
        name = genre.get("name")

        if type(genre_id) is not int or not isinstance(name, str) or not name:
            raise CatalogError("TMDB genre entry has invalid id or name")

        if genre_id in result:
            raise CatalogError(f"TMDB returned duplicate genre id {genre_id}")

        result[genre_id] = name

    return result


def _parse_movie(
        raw: Any,
        genres_by_id: dict[int, str]
) -> tuple[int, dict[str, Any]]:

    if not isinstance(raw, dict):
        raise CatalogError("TMDB movie entry must be an object")

    movie_id = raw.get("id")
    title = raw.get("title")
    overview = raw.get("overview")
    genre_ids = raw.get("genre_ids")
    release = raw.get("release_date")

    if type(movie_id) is not int or movie_id <= 0:
        raise CatalogError("TMDB movie id must be a positive integer")

    if not isinstance(title, str) or not title.strip():
        raise CatalogError(f"TMDB movie {movie_id} has no title")

    if not isinstance(overview, str):
        raise CatalogError(f"TMDB movie {movie_id} has an invalid overview")

    if (
        not isinstance(genre_ids, list) or
        any(
            type(value) is not int
            for value in genre_ids
        )
    ):
        raise CatalogError(f"TMDB movie {movie_id} has invalid genre ids")

    try:
        genre_names = [
            genres_by_id[value]
            for value in genre_ids
        ]
    except KeyError as error:
        raise CatalogError(
            f"TMDB returned unknown genre id {error.args[0]}"
        ) from None

    if release == "":
        release = None

    if release is not None:
        if not isinstance(release, str):
            raise CatalogError(
                f"TMDB movie {movie_id} has an invalid release date"
            )

        try:
            parsed_release = date.fromisoformat(release)
        except ValueError:
            raise CatalogError(
                f"TMDB movie {movie_id} has an invalid release date"
            ) from None

        if release != parsed_release.isoformat():
            raise CatalogError(
                f"TMDB movie {movie_id} has an invalid release date"
            )

    return movie_id, {
        "title": title.strip(),
        "genres": genre_names,
        "overview": overview,
        "release_date": release,
    }


def _download_catalog(
        token: str,
        max_pages: int
) -> tuple[list[dict[str, Any]], int]:

    if not 1 <= max_pages <= MAX_API_PAGES:
        raise ValueError(f"max_pages must be between 1 and {MAX_API_PAGES}")

    genres_by_id = _get_genres(token)

    movies: dict[int, dict[str, Any]] = {}
    page_limit: int | None = None
    pages_fetched = 0

    for page in range(1, max_pages + 1):
        query = urlencode(
            {
                "language": "en-US",
                "include_adult": "false",
                "page": page,
            }
        )

        payload = _request_json(
            f"{API_ROOT}/discover/movie?{query}",
            token,
        )

        reported_page = payload.get("page")
        total_pages = payload.get("total_pages")
        results = payload.get("results")

        if type(reported_page) is not int or reported_page != page:
            raise CatalogError(
                f"TMDB page {page} returned an invalid page number"
            )

        if type(total_pages) is not int or total_pages < 0:
            raise CatalogError("TMDB response has invalid total_pages")

        if not isinstance(results, list):
            raise CatalogError("TMDB response has no results list")

        pages_fetched += 1

        if page_limit is None:
            page_limit = min(max_pages, total_pages, MAX_API_PAGES)

        for raw in results:
            movie_id, movie = _parse_movie(
                raw,
                genres_by_id,
            )

            previous = movies.get(movie_id)

            if previous is not None and previous != movie:
                raise CatalogError(
                    f"TMDB returned conflicting duplicate movie id {movie_id}"
                )

            movies[movie_id] = movie

        if page >= page_limit:
            break

    if not movies:
        raise CatalogError("TMDB returned an empty catalog")

    return [
        dict(
            id=movie_id,
            **movies[movie_id],
        )
        for movie_id in sorted(movies)
    ], pages_fetched


def _validate_snapshot(
        payload: Any
) -> tuple[date, list[dict[str, Any]]]:

    if (
        not isinstance(payload, dict) or
        payload.get("schema_version") != SCHEMA_VERSION
    ):
        raise CatalogError("Unsupported or invalid catalog snapshot")

    raw_date = payload.get("snapshot_date")
    movies = payload.get("movies")

    if not isinstance(raw_date, str) or not isinstance(movies, list):
        raise CatalogError(
            "Catalog snapshot is missing snapshot_date or movies"
        )

    try:
        snapshot_date = date.fromisoformat(raw_date)
    except ValueError:
        raise CatalogError(
            "Catalog snapshot has invalid snapshot_date"
        ) from None

    seen: set[int] = set()

    for movie in movies:
        if not isinstance(movie, dict):
            raise CatalogError("Catalog snapshot movie must be an object")

        movie_id = movie.get("id")

        if type(movie_id) is not int or movie_id <= 0 or movie_id in seen:
            raise CatalogError(
                "Catalog snapshot has an invalid or duplicate movie id"
            )

        seen.add(movie_id)

        if (
            not isinstance(movie.get("title"), str) or
            not movie["title"].strip() or
            not isinstance(movie.get("overview"), str) or
            not isinstance(movie.get("genres"), list) or
            any(
                not isinstance(genre, str) or not genre
                for genre in movie["genres"]
            )
        ):
            raise CatalogError(
                f"Catalog snapshot movie {movie_id} has invalid text fields"
            )

        release = movie.get("release_date")

        if release is not None:
            if not isinstance(release, str):
                raise CatalogError(
                    f"Catalog snapshot movie {movie_id} has invalid release date"
                )

            try:
                parsed_release = date.fromisoformat(release)
            except ValueError:
                raise CatalogError(
                    f"Catalog snapshot movie {movie_id} has invalid release date"
                ) from None

            if release != parsed_release.isoformat():
                raise CatalogError(
                    f"Catalog snapshot movie {movie_id} has invalid release date"
                )

    return snapshot_date, movies


def _snapshot_files(
        path: Path
) -> list[Path]:

    if not path.exists():
        return []

    if not path.is_dir():
        raise CatalogError(f"Catalog cache path is not a directory: {path}")

    return list(path.glob("catalog-????-??-??.json"))


def load_catalog(
        path: Path,
        as_of: date
) -> dict[int, MovieCard]:
    """берём последний снимок на дату as_of и оставляем вышедшие фильмы

    без даты выхода нельзя подтвердить, что к этому дню фильм уже вышел,
    поэтому такие карточки пропускаем
    """

    dated_files: list[tuple[date, Path]] = []

    for file_path in _snapshot_files(path):
        prefix = "catalog-"
        suffix = ".json"

        if (
            not file_path.name.startswith(prefix) or
            not file_path.name.endswith(suffix)
        ):
            continue

        raw_date = file_path.name[len(prefix) : -len(suffix)]

        try:
            file_date = date.fromisoformat(raw_date)
        except ValueError:
            continue

        if raw_date == file_date.isoformat() and file_date <= as_of:
            dated_files.append((file_date, file_path))

    if not dated_files:
        raise FileNotFoundError(
            f"No TMDB catalog snapshot is available on or before {as_of}"
        )

    selected_date, selected_path = max(
        dated_files,
        key=lambda item: item[0],
    )

    try:
        payload = json.loads(selected_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as error:
        raise CatalogError(
            f"Cannot read catalog snapshot {selected_path.name}: {error}"
        ) from None

    snapshot_date, movies = _validate_snapshot(payload)

    if snapshot_date != selected_date:
        raise CatalogError(
            f"Snapshot filename does not match its date: {selected_path.name}"
        )

    result: dict[int, MovieCard] = {}

    for movie in movies:
        release_value = movie["release_date"]

        if release_value is None:
            continue

        release_date = date.fromisoformat(release_value)

        if release_date <= as_of:
            result[movie["id"]] = MovieCard(
                title=movie["title"],
                genres=list(movie["genres"]),
                overview=movie["overview"],
                release_date=release_date,
            )

    return result


def _write_snapshot(
        path: Path,
        snapshot_date: date,
        movies: list[dict[str, Any]],
        pages: int
) -> Path:

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = path / f"catalog-{snapshot_date.isoformat()}.json"

    payload = {
        "schema_version": SCHEMA_VERSION,
        "snapshot_date": snapshot_date.isoformat(),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source": f"{API_ROOT}/discover/movie",
        "pages_fetched": pages,
        "movies": movies,
    }

    temp_name: str | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_name = temp_file.name

            json.dump(
                payload,
                temp_file,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(
            temp_name,
            destination,
        )
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)

    return destination


def _today_utc() -> date:

    return datetime.now(timezone.utc).date()


def update_catalog(
        path: Path = DEFAULT_CACHE_PATH,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,
        refresh: bool = False,
        token: str | None = None
) -> Path:
    """заменяем старый снимок TMDB только после записи нового файла"""

    snapshot_date = _today_utc()
    destination = path / f"catalog-{snapshot_date.isoformat()}.json"

    if destination.exists() and not refresh:
        return destination

    if token is None:
        token = os.environ.get("TMDB_TOKEN")

    if not token:
        raise CatalogError(
            "Set TMDB_TOKEN to a TMDB API Read Access Token before updating"
        )

    movies, pages = _download_catalog(
        token,
        max_pages,
    )

    return _write_snapshot(
        path,
        snapshot_date,
        movies,
        pages,
    )


def _parse_date(
        value: str
) -> date:

    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("date must use YYYY-MM-DD") from None


def _main(
        argv: list[str] | None = None
) -> int:

    parser = argparse.ArgumentParser(description=__doc__)

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    update_parser = subparsers.add_parser(
        "update",
        help="download and cache a bounded TMDB sample",
    )

    update_parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
    )

    update_parser.add_argument(
        "--max-pages",
        type=int,
        default=DEFAULT_MAX_PAGES,
    )

    update_parser.add_argument(
        "--refresh",
        action="store_true",
        help="replace today's snapshot",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="read a local snapshot without network access",
    )

    inspect_parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
    )

    inspect_parser.add_argument(
        "--as-of",
        type=_parse_date,
        required=True,
    )

    args = parser.parse_args(argv)

    try:
        if args.command == "update":
            destination = update_catalog(
                args.cache,
                max_pages=args.max_pages,
                refresh=args.refresh,
            )

            print(f"Cached snapshot: {destination}")

            return 0

        catalog = load_catalog(
            args.cache,
            args.as_of,
        )

        print(f"{len(catalog)} released movies available as of {args.as_of}")

        for movie_id, card in list(catalog.items())[:5]:
            print(f"{movie_id}: {card.title} ({card.release_date})")

        return 0
    except (CatalogError, FileNotFoundError, OSError, ValueError) as error:
        print(
            f"tmdb_catalog: {error}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
