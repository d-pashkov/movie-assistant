from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.catalog import build_movies_dataframe
from movie_assistant.datasets.data import (
    build_ratings_dataframe,
    read_ratings_base,
    split_by_timestamp,
)
from movie_assistant.datasets.rating_stats import (
    calc_stats_by_movie,
    calc_stats_by_period,
)
from movie_assistant.evaluation.summaries import summarize_movies_dataframe
from movie_assistant.schemas import MovieRatings


class RatingDataFlowTests(TestCase):
    def setUp(self):

        self.ratings: list[MovieRatings] = [
            {
                "movie_id": 17,
                "rating": 2.0,
                "timestamp": 1577836799,
            },
            {
                "movie_id": 8,
                "rating": 3.5,
                "timestamp": 1577836800,
            },
            {
                "movie_id": 17,
                "rating": 5.0,
                "timestamp": 1577836801,
            },
        ]

    def test_period_columns_survive_growth_and_batch_boundaries(self):

        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.csv"

            path.write_text(
                "userId,movieId,rating,timestamp\n1,17,2,1\n2,8,5,1546300800\n"
                "3,17,4.5,2\n4,99,1,1577836800\n",
                encoding="utf-8",
            )

            training, validation, future = calc_stats_by_period(
                str(path),
                1,
            )

            self.assertEqual(
                set(training),
                {17},
            )

            self.assertEqual(
                set(validation),
                {8},
            )

            self.assertEqual(
                set(future),
                {99},
            )

            stats = training[17]

            self.assertEqual(
                stats["movie_ratings_count"],
                2,
            )

            self.assertEqual(
                stats["movie_high_ratings_count"],
                1,
            )

            self.assertEqual(
                stats["movie_ratings_sum"],
                6.5,
            )

            self.assertEqual(
                stats["movie_squared_ratings_sum"],
                24.25,
            )

            self.assertEqual(
                stats["movie_ratings_mean"],
                3.25,
            )

    def test_reader_keeps_individual_ratings_and_timestamps(self):

        with TemporaryDirectory() as directory:
            source = Path(directory) / "ratings.csv"

            source.write_text(
                "userId,movieId,rating,timestamp\n"
                "1,17,2.0,1577836799\n"
                "1,8,3.5,1577836800\n"
                "2,17,5.0,1577836801\n",
                encoding="utf-8",
            )

            self.assertEqual(
                read_ratings_base(str(source)),
                self.ratings,
            )

    def test_ratings_dataframe_keeps_movie_ids_and_order(self):

        table = build_ratings_dataframe(self.ratings)

        rows = list(
            table.itertuples(
                index=False,
                name=None,
            )
        )

        self.assertEqual(
            rows,
            [
                (17, 2.0, 1577836799),
                (8, 3.5, 1577836800),
                (17, 5.0, 1577836801),
            ],
        )

    def test_split_uses_timestamp_and_keeps_order_within_each_part(self):

        early, boundary, late = self.ratings
        rows = [late, early, boundary]

        train, held_out = split_by_timestamp(
            rows,
            1577836800,
        )

        self.assertEqual(
            train,
            [early],
        )

        self.assertEqual(
            held_out,
            [late, boundary],
        )

        self.assertEqual(
            rows,
            [late, early, boundary],
        )

    def test_statistics_include_repeated_ratings_for_one_movie(self):

        result = calc_stats_by_movie(self.ratings)

        self.assertEqual(
            result[17]["movie_ratings_count"],
            2,
        )

        self.assertEqual(
            result[17]["movie_ratings_mean"],
            3.5,
        )

    def test_new_catalog_can_feed_the_existing_summary(self):

        catalog = build_movies_dataframe(
            [
                {
                    "movie_id": 17,
                    "title": "A",
                    "year": None,
                    "genres": ["Drama"],
                    "movie_ratings_count": 2,
                    "movie_ratings_mean": 3.5,
                },
            ]
        )

        summary = summarize_movies_dataframe(catalog)

        self.assertEqual(
            summary["rated_movie_count"],
            1,
        )

        self.assertEqual(
            summary["rating_count_total"],
            2,
        )


if __name__ == "__main__":
    main()
