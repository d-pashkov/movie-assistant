from contextlib import redirect_stdout
from io import StringIO
from unittest import (
    TestCase,
    main,
)

import pandas as pd

from movie_assistant.datasets.catalog import build_movies_dataframe
from movie_assistant.evaluation.summaries import summarize_movies_by_genre


GENRE_COLUMNS = ("genre", "genres")
COUNT_COLUMNS = {"movie_count", "rated_movie_count", "unrated_movie_count"}


def sample_catalog():

    return build_movies_dataframe(
        [
            {
                "movie_id": movie_id,
                "title": f"Movie {movie_id}",
                "year": None,
                "genres": genres,
                "movie_ratings_count": count,
                "movie_ratings_mean": mean,
            }
            for movie_id, genres, count, mean in [
                (20, ["Drama", "Comedy", "Action"], 2, 4.5),
                (7, ["Drama", "Mystery"], 0, None),
                (90, ["Comedy"], 3, 3.0),
                (14, [], 1, 4.0),
            ]
        ]
    )


class GenreSummaryTests(TestCase):
    def assert_minimum_schema(
            self,
            result
    ):

        self.assertIsInstance(
            result,
            pd.DataFrame,
        )

        self.assertTrue(set(GENRE_COLUMNS).intersection(result.columns))
        self.assertFalse(COUNT_COLUMNS.difference(result.columns))

    def test_schema(self):

        result = summarize_movies_by_genre(sample_catalog())

        self.assert_minimum_schema(result)

    def test_totals_in_each_genre(self):

        result = summarize_movies_by_genre(sample_catalog())

        self.assertEqual(
            list(result["movie_count"]),
            [1, 2, 2, 1],
        )

        if "rating_count_total" in result.columns:
            self.assertEqual(
                list(result["rating_count_total"]),
                [2, 5, 2, 0],
            )

    def test_movies_with_and_without_mean(self):

        result = summarize_movies_by_genre(sample_catalog())

        counts = result[["rated_movie_count", "unrated_movie_count"]]

        expected = [
            [1, 0],
            [2, 0],
            [1, 1],
            [0, 1],
        ]

        self.assertEqual(
            counts.values.tolist(),
            expected,
        )

    def test_sorted_genres_and_index_after_reordering_input(self):

        catalog = sample_catalog().iloc[[3, 1, 0, 2]]
        catalog.index = [30, -7, 20, 15]

        result = summarize_movies_by_genre(catalog)

        genre_column = next(
            name
            for name in GENRE_COLUMNS
            if name in result
        )

        self.assertEqual(
            list(result[genre_column]),
            ["Action", "Comedy", "Drama", "Mystery"],
        )

        pd.testing.assert_index_equal(
            result.index,
            pd.RangeIndex(4),
        )

    def test_empty_catalog(self):

        result = summarize_movies_by_genre(build_movies_dataframe([]))

        self.assert_minimum_schema(result)

        self.assertEqual(
            len(result),
            0,
        )

    def test_catalog_without_genres(self):

        catalog = sample_catalog()
        catalog["genres"] = [[] for _ in range(len(catalog))]

        result = summarize_movies_by_genre(catalog)

        self.assert_minimum_schema(result)

        self.assertEqual(
            len(result),
            0,
        )

    def test_preserves_catalog_and_returns_without_printing(self):

        catalog = sample_catalog()
        before = sample_catalog()

        output = StringIO()

        with redirect_stdout(output):
            result = summarize_movies_by_genre(movies_df=catalog)

        pd.testing.assert_frame_equal(
            catalog,
            before,
        )

        self.assertIsNot(
            result,
            catalog,
        )

        self.assertEqual(
            output.getvalue(),
            "",
        )


if __name__ == "__main__":
    main()
