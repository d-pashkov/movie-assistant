from math import sqrt
from movie_assistant.datasets.content_data import ContentIndex


def build_content_profile(
        high_rated_tmdb_ids: set[int],
        index: ContentIndex
) -> dict[str, float]:

    content_profile: dict[str, float] = {}

    for tmdb_id in high_rated_tmdb_ids:
        movie_vector = index.vectors_by_movie.get(tmdb_id, {})

        for feature, weight in movie_vector.items():
            content_profile[feature] = (
                content_profile.get(feature, 0.0) + weight
            )

    weights_squares_sum = sum(
        weight**2
        for weight in content_profile.values()
    )

    norm = sqrt(weights_squares_sum)

    if norm == 0:
        return {}

    for feature in content_profile:
        content_profile[feature] /= norm

    return content_profile


def score_content_candidates(
        profile: dict[str, float],
        rated_tmdb_ids: set[int],
        index: ContentIndex
) -> dict[int, float]:

    scores: dict[int, float] = {}

    for feature, profile_weight in profile.items():
        movies = index.movies_by_feature.get(feature, {})

        for tmdb_id, movie_weight in movies.items():
            if tmdb_id in rated_tmdb_ids:
                continue

            scores[tmdb_id] = (
                scores.get(tmdb_id, 0.0) + profile_weight * movie_weight
            )

    return scores
