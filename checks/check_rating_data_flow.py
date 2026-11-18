from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.data import (
    build_ratings_dataframe,
    read_ratings_base,
    split_by_timestamp,
)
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


if __name__ == "__main__":
    main()
