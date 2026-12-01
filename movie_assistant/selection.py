"""подбор фильмов из общего каталога для одного зрителя или компании"""

import csv
from dataclasses import dataclass
from datetime import (
    UTC,
    datetime,
)
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from movie_assistant import ROOT
from movie_assistant.datasets.catalog_matching import build_movie_id_index
from movie_assistant.datasets.content_data import build_content_index
from movie_assistant.datasets.data import read_movies_base
from movie_assistant.datasets.embeddings import load_example
from movie_assistant.datasets.snapshot import prepare_snapshot
from movie_assistant.models.embedding_recommendations import (
    build_embedding_profile,
    score_embedding_candidates,
)
from movie_assistant.models.hybrid import (
    Ranking,
    Rule,
    Scores,
    available_mean,
    blend,
    content_matrix,
    group_scores,
    similarities,
)
from movie_assistant.schemas import (
    MovieInfo,
    MovieLensId,
    MovieLink,
    TmdbId,
)


@dataclass
class Library:
    movies: dict[int, MovieInfo]
    catalog: Ranking
    content: csr_matrix
    features: list[str]
    audience: csr_matrix | None = None
    vectors: dict[int, Scores] | None = None
    weight: float = 0.5

    @property
    def genres(self) -> set[str]:

        return {
            genre
            for movie in self.movies.values()
            for genre in movie["genres"]
        }

    def profile(
            self,
            liked: set[int]
    ) -> tuple[Scores, Scores, Scores]:

        rows = sorted(
            self.catalog.positions[key]
            for key in liked
        )

        lexical = similarities(
            self.content,
            rows,
        )

        if self.audience is not None:
            other = similarities(
                self.audience,
                rows,
            )
        else:
            vectors = self.vectors or {}

            profile = build_embedding_profile(
                liked,
                vectors,
            )

            scores = score_embedding_candidates(
                profile,
                set(),
                vectors,
            )

            other = np.full(
                len(self.movies),
                np.nan,
            )

            for key, value in scores.items():
                other[self.catalog.positions[key]] = (1 + value) / 2

        return (
            lexical,
            other,
            blend(
                lexical,
                other,
                self.weight,
            ),
        )

    def recommend(
            self,
            members: list[dict],
            rule: Rule
    ) -> list[dict]:

        if not isinstance(members, list) or not 1 <= len(members) <= 8:
            raise ValueError("Добавьте от одного до восьми участников")

        blocked: set[int] = set()
        profiles = []
        allowed_genres = self.genres

        for member in members:
            check_member(
                member,
                self.movies,
                allowed_genres,
            )

            liked = set(member["liked"])
            blocked.update(liked)
            blocked.update(member["excluded"])

            required, denied = (
                set(member["genres"]),
                set(member["blocked_genres"]),
            )

            low, high = member["min_year"], member["max_year"]

            if required or denied or low or high:
                for key, movie in self.movies.items():
                    year = movie["year"]
                    genres = movie["genres"]

                    if (
                        not required.issubset(genres) or
                        not denied.isdisjoint(genres) or
                        (denied and not genres) or
                        (low and (year is None or year < low)) or
                        (high and (year is None or year > high))
                    ):
                        blocked.add(key)

            profiles.append(self.profile(liked))

        means = [
            (available_mean(left), available_mean(right))
            for left, right, _ in profiles
        ]

        combined = group_scores(
            [
                profile[2]
                for profile in profiles
            ],
            rule,
        )

        top = self.catalog.top(
            combined,
            blocked,
        )

        results = []

        for key in top:
            i = self.catalog.positions[key]
            reasons = []

            for member, (lexical, other, total), (left, right) in zip(
                members,
                profiles,
                means,
            ):
                if not np.isfinite(total[i]):
                    reasons.append(None)
                    continue

                rows = [
                    self.catalog.positions[k]
                    for k in sorted(member["liked"])
                ]

                profile = np.asarray(self.content[rows].sum(axis=0)).ravel()
                terms = []

                if np.isfinite(lexical[i]):
                    profile /= np.linalg.norm(profile)
                    vector = self.content.getrow(i)

                    terms = sorted(
                        [
                            (self.features[j], float(profile[j] * value))
                            for j, value in zip(
                                vector.indices,
                                vector.data,
                            )
                            if profile[j]
                        ],
                        key=lambda pair: (-pair[1], pair[0]),
                    )[:3]

                reasons.append(
                    {
                        "score": float(total[i]),
                        "content": finite(lexical[i]),
                        "other": finite(other[i]),
                        "content_fill": left if np.isnan(lexical[i]) else None,
                        "other_fill": right if np.isnan(other[i]) else None,
                        "matches": terms,
                    }
                )

            results.append(
                {
                    **self.movies[key],
                    "score": finite(combined[i]),
                    "members": reasons,
                    "ratings": int(self.catalog.popularity[i]),
                }
            )

        return results


def finite(
        value: float
) -> float | None:

    return float(value) if np.isfinite(value) else None


def check_member(
        member: dict,
        movies: dict[int, MovieInfo],
        genres: set[str]
) -> None:

    fields = {
        "liked",
        "excluded",
        "genres",
        "blocked_genres",
        "min_year",
        "max_year",
    }

    if not isinstance(member, dict) or set(member) != fields:
        raise ValueError("Проверьте поля профиля")

    for field in ("liked", "excluded", "genres", "blocked_genres"):
        values = member[field]
        films = field in ("liked", "excluded")
        allowed = movies if films else genres

        if (
            not isinstance(values, list) or
            any(
                type(value) is not (int if films else str) or value not in allowed
                for value in values
            )
        ):
            raise ValueError("Неизвестный фильм или жанр")

    if (
        set(member["liked"]) & set(member["excluded"]) or
        set(member["genres"]) & set(member["blocked_genres"])
    ):
        raise ValueError("Один пункт одновременно выбран и запрещён")

    low, high = member["min_year"], member["max_year"]

    if any(
        v is not None and (type(v) is not int or not 1870 <= v <= 2100)
        for v in (low, high)
    ):
        raise ValueError("Укажите годы от 1870 до 2100")

    if low and high and low > high:
        raise ValueError("Проверьте порядок годов")


def load_library(
        folder: Path | None = None,
        cache: Path | None = None
) -> Library:

    today = datetime.now(UTC).date()

    descriptions = {}
    vectors = None
    snapshot = None
    mapped: dict[int, int] = {}

    if folder:
        start = int(
            datetime.combine(
                today,
                datetime.min.time(),
                tzinfo=UTC,
            ).timestamp()
        )

        snapshot = prepare_snapshot(
            folder,
            set(),
            start,
            start + 1,
        )

    if cache:
        from movie_assistant.integrations.tmdb_catalog import load_catalog

        cards = load_catalog(
            cache,
            today,
        )

        conflicts = set()

        if folder:
            with (folder / "links.csv").open(
                encoding="utf-8",
                newline="",
            ) as stream:
                index = build_movie_id_index(
                    MovieLink(
                        MovieLensId(int(row["movieId"])),
                        TmdbId(int(row["tmdbId"])),
                    )
                    for row in csv.DictReader(stream)
                    if row["tmdbId"]
                )

            conflicts = index.conflicting_tmdb_ids

            mapped = {
                int(k): int(v)
                for k, v in index.movie_id_by_tmdb_id.items()
            }

        movies = {
            key: MovieInfo(
                movie_id=key,
                title=card.title,
                genres=card.genres,
                year=card.release_date.year,
            )
            for key, card in cards.items()
            if key not in conflicts
        }

        descriptions = {
            key: cards[key].overview
            for key in movies
        }
    elif folder and snapshot:
        movies = {
            m["movie_id"]: m
            for m in read_movies_base(str(folder / "movies.csv"))
            if m["movie_id"] in snapshot.catalog.positions
        }

        if not movies:
            raise ValueError("В выбранном каталоге нет доступных фильмов")

        return Library(
            movies,
            snapshot.catalog,
            snapshot.content,
            snapshot.features,
            snapshot.audience,
            # вес с валидации 2019 года, см. results/hybrid/movielens.json
            weight=0.25,
        )
    else:
        movies = {
            m["movie_id"]: m
            for m in read_movies_base(str(ROOT / "examples/films.csv"))
        }

        descriptions, vectors = load_example()

    if not movies:
        raise ValueError("В выбранном каталоге нет доступных фильмов")

    ids = sorted(movies)

    counts = np.zeros(
        len(ids),
        dtype=np.int64,
    )

    audience = None

    if snapshot:
        positions = snapshot.catalog.positions

        linked = [
            (i, positions[mapped[key]])
            for i, key in enumerate(ids)
            if key in mapped and mapped[key] in positions
        ]

        rows = [r for r, _ in linked]
        cols = [c for _, c in linked]

        counts[rows] = snapshot.catalog.popularity[cols]

        links = csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(len(ids), len(positions)),
        )

        audience = links @ snapshot.audience

    index = build_content_index(
        {
            key: movies[key]["genres"]
            for key in ids
        },
        descriptions,
    )

    return Library(
        movies,
        Ranking(
            ids,
            counts,
        ),
        content_matrix(
            ids,
            index,
        ),
        list(index.movies_by_feature),
        audience,
        vectors,
    )
