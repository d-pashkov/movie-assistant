def sort_movies_by_ratings_count(
        movies: dict[int, int]
) -> list[int]:

    return sorted(
        movies,
        key=lambda movie_id: (-movies[movie_id], movie_id),
    )


def generate_top_K_recommendations(
        sorted_movies_ids: list[int],
        rated_movie_ids: set[int],
        K: int
) -> list[int]:

    if K <= 0:
        raise ValueError("K должно быть положительным")

    recommendations: list[int] = []

    for movie_id in sorted_movies_ids:
        if movie_id not in rated_movie_ids:
            recommendations.append(movie_id)

            if len(recommendations) == K:
                break

    return recommendations
