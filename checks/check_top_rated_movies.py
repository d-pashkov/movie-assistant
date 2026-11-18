from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.catalog import get_top_rated_movies
from movie_assistant.schemas import MovieWithRatings


class TopRatedMoviesTests(TestCase):
    def test_top_rated_movies(self):

        movies: list[MovieWithRatings] = [
            {
                "movie_id": movie_id,
                "title": f"Movie {movie_id}",
                "year": None,
                "genres": ["Drama"],
                "movie_ratings_count": count,
                "movie_ratings_mean": mean,
            }
            for movie_id, count, mean in [
                (40, 2, 5.0),
                (20, 10, 4.5),
                (30, 0, None),
                (10, 12, 4.5),
                (50, 11, 4.0),
            ]
        ]

        original = deepcopy(movies)

        cases = [
            (movies, 10, 2, [20, 10]),
            (movies, 10, 10, [20, 10, 50]),
            ([movies[4], movies[3], movies[1]], 10, 3, [10, 20, 50]),
            (movies, 13, 2, []),
            (movies, 10, 0, []),
            ([], 10, 2, []),
        ]

        for records, minimum, limit, expected_ids in cases:
            with self.subTest(
                movie_count=len(records),
                minimum=minimum,
                limit=limit,
            ):
                output = StringIO()
                before = deepcopy(records)

                with redirect_stdout(output):
                    result = get_top_rated_movies(
                        records,
                        minimum,
                        limit,
                    )

                self.assertEqual(
                    [
                        movie["movie_id"]
                        for movie in result
                    ],
                    expected_ids,
                )

                self.assertIsNot(
                    result,
                    records,
                )

                self.assertEqual(
                    records,
                    before,
                )

                self.assertEqual(
                    output.getvalue(),
                    "",
                )

                for movie in result:
                    self.assertEqual(
                        movie,
                        next(
                            item
                            for item in before
                            if item["movie_id"] == movie["movie_id"]
                        ),
                    )

        without_mean = deepcopy(movies)
        without_mean[1]["movie_ratings_mean"] = None

        before = deepcopy(without_mean)

        result = get_top_rated_movies(
            without_mean,
            10,
            2,
        )

        self.assertEqual(
            [
                movie["movie_id"]
                for movie in result
            ],
            [10, 50],
        )

        self.assertEqual(
            get_top_rated_movies(
                without_mean,
                10,
                0,
            ),
            [],
        )

        self.assertEqual(
            get_top_rated_movies(
                [without_mean[1]],
                10,
                2,
            ),
            [],
        )

        self.assertEqual(
            without_mean,
            before,
        )

        self.assertEqual(
            movies,
            original,
        )


if __name__ == "__main__":
    main()
