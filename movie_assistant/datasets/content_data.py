from collections import Counter
from math import (
    hypot,
    log,
)
from re import findall
from typing import NamedTuple


class ContentIndex(NamedTuple):
    vectors_by_movie: dict[int, dict[str, float]]
    movies_by_feature: dict[str, dict[int, float]]


def build_content_index(
        genres_by_movie: dict[int, list[str]],
        descriptions_by_movie: dict[int, str]
) -> ContentIndex:

    vectors_by_movie: dict[int, dict[str, float]] = {}
    movies_by_feature: dict[str, dict[int, float]] = {}
    document_counts: Counter[str] = Counter()

    for tmdb_id, genres in genres_by_movie.items():
        vector = {
            f"genre:{genre}": 1.0
            for genre in genres
        }

        description = descriptions_by_movie.get(tmdb_id, "")

        for word in findall(
            r"\w+",
            description.casefold(),
        ):
            feature = f"word:{word}"
            vector[feature] = vector.get(feature, 0.0) + 1.0

        vectors_by_movie[tmdb_id] = vector
        document_counts.update(vector.keys())

    movies_count = len(vectors_by_movie)

    idf = {
        feature: 1 + log((1 + movies_count) / (1 + count))
        for feature, count in document_counts.items()
    }

    for tmdb_id, vector in vectors_by_movie.items():
        for feature in vector:
            vector[feature] *= idf[feature]

        norm = hypot(*vector.values())

        for feature, weight in vector.items():
            vector[feature] = weight / norm

            if feature not in movies_by_feature:
                movies_by_feature[feature] = {}

            movies_by_feature[feature][tmdb_id] = vector[feature]

    return ContentIndex(
        vectors_by_movie,
        movies_by_feature,
    )
