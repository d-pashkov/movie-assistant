from unittest import (
    TestCase,
    main,
)

import pandas as pd

from movie_assistant.datasets.catalog import build_movies_dataframe
from movie_assistant.evaluation.summaries import summarize_movies_by_year


def sample_catalog():

    return pd.DataFrame(
        {
            "movie_id": [31, 12, 47, 83, 26],
            "title": ["A", "B", "C", "D", "E"],
            "year": [2004, 1998, None, 1986, 1998],
            "genres": [
                ["Drama"],
                [],
                ["Comedy"],
                [],
                ["Drama", "Comedy"],
            ],
            "rating_count": [2, 0, 2, 1, 1],
            "rating_mean": [4.0, None, 4.5, 3.0, 4.0],
        },
        index=[20, 3, 45, -4, 8],
    )


class YearSummaryTests(TestCase):
    def assert_summary(
            self,
            result,
            expected_rows
    ):

        self.assertIsInstance(
            result,
            pd.DataFrame,
        )

        self.assertEqual(
            result.columns.tolist(),
            ["year", "movie_count"],
        )

        self.assertEqual(
            list(
                result.itertuples(
                    index=False,
                    name=None,
                )
            ),
            expected_rows,
        )

    def test_counts_and_year_order(self):

        result = summarize_movies_by_year(sample_catalog())

        self.assert_summary(
            result,
            [(1986, 1), (1998, 2), (2004, 1)],
        )

    def test_missing_year_with_year_in_title(self):

        catalog = sample_catalog()
        catalog.loc[catalog["movie_id"] == 47, "title"] = "Film (2004)"

        result = summarize_movies_by_year(catalog)

        self.assert_summary(
            result,
            [(1986, 1), (1998, 2), (2004, 1)],
        )

    def test_total_after_year_becomes_known(self):

        catalog = sample_catalog()
        catalog.loc[catalog["movie_id"] == 47, "year"] = 2004

        result = summarize_movies_by_year(catalog)

        self.assert_summary(
            result,
            [(1986, 1), (1998, 2), (2004, 2)],
        )

        self.assertEqual(
            result["movie_count"].sum(),
            catalog["year"].count(),
        )

    def test_empty_catalog(self):

        result = summarize_movies_by_year(build_movies_dataframe([]))

        self.assert_summary(
            result,
            [],
        )

    def test_all_years_missing(self):

        catalog = sample_catalog()
        catalog["year"] = None

        self.assert_summary(
            summarize_movies_by_year(catalog),
            [],
        )

    def test_input_preserved(self):

        catalog = sample_catalog()
        before = sample_catalog()

        result = summarize_movies_by_year(catalog)

        self.assertIsNot(
            result,
            catalog,
        )

        pd.testing.assert_frame_equal(
            catalog,
            before,
        )


if __name__ == "__main__":
    main()
