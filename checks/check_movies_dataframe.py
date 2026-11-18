from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from typing import cast
from unittest import (
    TestCase,
    main,
)

import pandas as pd

from movie_assistant.datasets.catalog import build_movies_dataframe
from movie_assistant.evaluation.summaries import summarize_movies_dataframe
from movie_assistant.schemas import MovieWithRatings


COLUMNS = [
    "movie_id",
    "title",
    "year",
    "genres",
    "movie_ratings_count",
    "movie_ratings_mean",
]

SUMMARY_KEYS = {
    "movie_count",
    "rated_movie_count",
    "unrated_movie_count",
    "rating_count_total",
}


def sample_movies() -> list[MovieWithRatings]:

    return [
        {
            "movie_id": movie_id,
            "title": f"Movie {movie_id}",
            "year": year,
            "genres": genres,
            "movie_ratings_count": count,
            "movie_ratings_mean": mean,
        }
        for movie_id, year, genres, count, mean in [
            (20, 2001, ["Drama", "Comedy"], 2, 4.5),
            (7, None, [], 0, None),
            (90, None, ["Action"], 3, 3.0),
        ]
    ]


class MoviesDataFrameTests(TestCase):
    def test_build_nonempty(self):

        movies = sample_movies()
        before = deepcopy(movies)

        output = StringIO()

        with redirect_stdout(output):
            result = build_movies_dataframe(movies)

        self.assertIsInstance(
            result,
            pd.DataFrame,
        )

        self.assertEqual(
            len(result),
            3,
        )

        self.assertEqual(
            [
                name
                for name in result.columns
                if name in COLUMNS
            ],
            COLUMNS,
        )

        self.assertEqual(
            list(result.index),
            [0, 1, 2],
        )

        for position, movie in enumerate(before):
            for field in COLUMNS:
                with self.subTest(
                    position=position,
                    field=field,
                ):
                    value = result.iloc[position][field]

                    if movie[field] is None:
                        self.assertTrue(pd.isna(value))
                    else:
                        self.assertEqual(
                            value,
                            movie[field],
                        )

        self.assertEqual(
            movies,
            before,
        )

        self.assertEqual(
            output.getvalue(),
            "",
        )

        self.assertIsNot(
            result,
            build_movies_dataframe(movies),
        )

    def test_build_column_order(self):

        movies = [
            cast(
                MovieWithRatings,
                dict(reversed(list(movie.items()))),
            )
            for movie in sample_movies()
        ]

        result = build_movies_dataframe(movies)

        self.assertEqual(
            [
                name
                for name in result.columns
                if name in COLUMNS
            ],
            COLUMNS,
        )

    def test_build_empty(self):

        result = build_movies_dataframe([])

        self.assertEqual(
            len(result),
            0,
        )

        self.assertEqual(
            [
                name
                for name in result.columns
                if name in COLUMNS
            ],
            COLUMNS,
        )

        self.assertEqual(
            list(result.index),
            [],
        )

    def test_summary_values(self):

        movies = sample_movies()

        cases = [
            (movies, [3, 2, 1, 5]),
            ([movies[1]], [1, 0, 1, 0]),
            ([movies[0], movies[2]], [2, 2, 0, 5]),
            ([], [0, 0, 0, 0]),
        ]

        for records, values in cases:
            with self.subTest(movie_count=len(records)):
                frame = pd.DataFrame(
                    records,
                    columns=COLUMNS,
                )

                before = frame.copy(deep=True)
                genres_before = deepcopy(list(frame["genres"]))

                output = StringIO()

                with redirect_stdout(output):
                    result = summarize_movies_dataframe(frame)

                expected = dict(
                    zip(
                        [
                            "movie_count",
                            "rated_movie_count",
                            "unrated_movie_count",
                            "rating_count_total",
                        ],
                        values,
                    )
                )

                self.assertEqual(
                    result,
                    expected,
                )

                pd.testing.assert_frame_equal(
                    frame,
                    before,
                )

                self.assertEqual(
                    list(frame["genres"]),
                    genres_before,
                )

                self.assertEqual(
                    output.getvalue(),
                    "",
                )

                self.assertIsNot(
                    result,
                    summarize_movies_dataframe(frame),
                )

    def test_summary_python_ints(self):

        frame = pd.DataFrame(
            sample_movies(),
            columns=COLUMNS,
        )

        result = summarize_movies_dataframe(frame)

        wrong_types = {
            key: type(value).__name__
            for key, value in result.items()
            if type(value) is not int
        }

        self.assertFalse(
            wrong_types,
            wrong_types,
        )

    def test_summary_named_argument(self):

        frame = pd.DataFrame(
            sample_movies(),
            columns=COLUMNS,
        )

        result = summarize_movies_dataframe(movies_df=frame)

        self.assertEqual(
            set(result),
            SUMMARY_KEYS,
        )

    def test_empty_chain(self):

        result = summarize_movies_dataframe(build_movies_dataframe([]))

        self.assertEqual(
            result,
            {key: 0 for key in SUMMARY_KEYS},
        )


if __name__ == "__main__":
    main()
