from copy import deepcopy
from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.catalog import merge_movies_with_ratings
from movie_assistant.schemas import (
    MovieInfo,
    StatsByMovie,
)


class MergeMoviesWithRatingsTests(TestCase):
    def test_merge_movies_with_ratings(self):

        movies_base: list[MovieInfo] = [
            {
                "movie_id": 20,
                "title": "Twenty",
                "year": 2001,
                "genres": ["Comedy"],
            },
            {
                "movie_id": 30,
                "title": "Thirty",
                "year": None,
                "genres": [],
            },
            {
                "movie_id": 10,
                "title": "Ten",
                "year": None,
                "genres": ["Drama", "Action"],
            },
        ]

        ratings_stats: dict[int, StatsByMovie] = {
            10: {
                "movie_ratings_count": 3,
                "rating_threshold": 4.0,
                "movie_high_ratings_count": 1,
                "movie_ratings_sum": 9.0,
                "movie_squared_ratings_sum": 29.0,
                "movie_ratings_mean": 3.0,
            },
            20: {
                "movie_ratings_count": 1,
                "rating_threshold": 4.0,
                "movie_high_ratings_count": 1,
                "movie_ratings_sum": 4.5,
                "movie_squared_ratings_sum": 20.25,
                "movie_ratings_mean": 4.5,
            },
            99: {
                "movie_ratings_count": 2,
                "rating_threshold": 4.0,
                "movie_high_ratings_count": 1,
                "movie_ratings_sum": 8.0,
                "movie_squared_ratings_sum": 34.0,
                "movie_ratings_mean": 4.0,
            },
        }

        original_movies = deepcopy(movies_base)
        original_stats = deepcopy(ratings_stats)

        result = merge_movies_with_ratings(
            movies_base=movies_base,
            stats_by_movies=ratings_stats,
        )

        self.assertIsNot(
            result,
            movies_base,
        )

        self.assertEqual(
            [
                movie["movie_id"]
                for movie in result
            ],
            [20, 30, 10],
        )

        self.assertEqual(
            [
                (movie["movie_ratings_count"], movie["movie_ratings_mean"])
                for movie in result
            ],
            [(1, 4.5), (0, None), (3, 3.0)],
        )

        for original, merged in zip(
            movies_base,
            result,
        ):
            self.assertIsNot(
                merged,
                original,
            )

            self.assertEqual(
                merged["movie_id"],
                original["movie_id"],
            )

            self.assertEqual(
                merged["title"],
                original["title"],
            )

            self.assertEqual(
                merged["year"],
                original["year"],
            )

            self.assertEqual(
                merged["genres"],
                original["genres"],
            )

        self.assertEqual(
            movies_base,
            original_movies,
        )

        self.assertEqual(
            ratings_stats,
            original_stats,
        )

        empty_movies: list[MovieInfo] = []

        empty_result = merge_movies_with_ratings(
            empty_movies,
            ratings_stats,
        )

        self.assertEqual(
            empty_result,
            [],
        )

        self.assertIsNot(
            empty_result,
            empty_movies,
        )

        without_stats = merge_movies_with_ratings(
            movies_base,
            {},
        )

        self.assertEqual(
            [
                movie["movie_id"]
                for movie in without_stats
            ],
            [20, 30, 10],
        )

        for original, merged in zip(
            movies_base,
            without_stats,
        ):
            self.assertIsNot(
                merged,
                original,
            )

            self.assertEqual(
                merged["movie_id"],
                original["movie_id"],
            )

            self.assertEqual(
                merged["title"],
                original["title"],
            )

            self.assertEqual(
                merged["year"],
                original["year"],
            )

            self.assertEqual(
                merged["genres"],
                original["genres"],
            )

            self.assertEqual(
                merged["movie_ratings_count"],
                0,
            )

            self.assertIsNone(merged["movie_ratings_mean"])

        result[0]["title"] = "Changed in result"

        self.assertEqual(
            result[1]["title"],
            "Thirty",
        )

        self.assertEqual(
            result[2]["title"],
            "Ten",
        )

        self.assertEqual(
            movies_base,
            original_movies,
        )

        self.assertEqual(
            ratings_stats,
            original_stats,
        )


if __name__ == "__main__":
    main()
