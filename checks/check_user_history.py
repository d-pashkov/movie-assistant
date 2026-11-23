from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)
from unittest.mock import patch

from movie_assistant.datasets.data import read_ratings_batches
from movie_assistant.schemas import UserRatings
from movie_assistant.datasets.user_history import collect_user_history


class UserHistoryTests(TestCase):
    def setUp(self):

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = Path(directory.name) / "ratings.csv"

        source.write_text(
            "userId,movieId,rating,timestamp\n"
            "7,17,4.0,99\n9,17,2.0,98\n7,25,1.0,99\n"
            "7,17,3.0,95\n7,30,5.0,100\n11,40,5.0,101\n"
            "88,7,5.0,97\n",
            encoding="utf-8",
        )

        self.path = str(source)

        self.users = {7, 9, 11, 999999}

    def test_loader_modes_are_independent(self):

        for args in [(), (True,), ()]:
            batches = list(
                read_ratings_batches(
                    self.path,
                    3,
                    *args,
                )
            )

            self.assertEqual(
                [len(batch) for batch in batches],
                [3, 3, 1],
            )

            expected = {
                "movieId": "int64",
                "rating": "float64",
                "timestamp": "int64",
            }

            if args:
                expected["userId"] = "int64"

            self.assertEqual(
                batches[0].dtypes.astype(str).to_dict(),
                expected,
            )

    def test_schema(self):

        histories = collect_user_history(
            self.path,
            batch_size=2,
            user_ids=self.users,
            timestamp_cutoff=100,
        )

        self.assertEqual(
            set(histories[7]),
            UserRatings.__required_keys__,
        )

    def test_events_and_cutoff_across_batches(self):

        for size in (1, 2, 7):
            with self.subTest(size=size):
                histories = collect_user_history(
                    self.path,
                    batch_size=size,
                    user_ids=self.users,
                    timestamp_cutoff=100,
                )

                self.assertEqual(
                    set(histories),
                    {7, 9, 11, 999999},
                )

                self.assertEqual(
                    histories[7]["ratings"],
                    [
                        {
                            "user_id": 7,
                            "movie_id": 17,
                            "rating": 4.0,
                            "timestamp": 99,
                        },
                        {
                            "user_id": 7,
                            "movie_id": 25,
                            "rating": 1.0,
                            "timestamp": 99,
                        },
                        {
                            "user_id": 7,
                            "movie_id": 17,
                            "rating": 3.0,
                            "timestamp": 95,
                        },
                    ],
                )

                self.assertEqual(
                    histories[7]["rated_movie_ids"],
                    {17, 25},
                )

                self.assertEqual(
                    histories[9]["rated_movie_ids"],
                    {17},
                )

                self.assertEqual(
                    len(histories[9]["ratings"]),
                    1,
                )

    def test_threshold_and_repeated_movie(self):

        histories = collect_user_history(
            self.path,
            batch_size=2,
            user_ids=self.users,
            timestamp_cutoff=101,
        )

        self.assertEqual(
            histories[7].get("high_rated_movie_ids"),
            {17, 30},
        )

        self.assertEqual(
            histories[9].get("high_rated_movie_ids"),
            set(),
        )

    def test_empty_profiles_are_independent(self):

        histories = collect_user_history(
            self.path,
            batch_size=2,
            user_ids=self.users,
            timestamp_cutoff=100,
        )

        for field, value in histories[11].items():
            self.assertFalse(value)
            self.assertFalse(histories[999999][field])

            self.assertIsNot(
                value,
                histories[999999][field],
            )

    def test_empty_request_skips_csv(self):

        with patch(
            "movie_assistant.datasets.user_history.read_ratings_batches",
            return_value=iter(()),
        ) as read:
            self.assertEqual(
                collect_user_history(
                    self.path,
                    batch_size=2,
                    user_ids=set(),
                    timestamp_cutoff=100,
                ),
                {},
            )

            read.assert_not_called()

    def test_column_order(self):

        Path(self.path).write_text(
            "movieId,userId,rating,timestamp\n17,7,4.0,99\n",
            encoding="utf-8",
        )

        result = collect_user_history(
            self.path,
            batch_size=2,
            user_ids={7},
            timestamp_cutoff=100,
        )

        self.assertEqual(
            result[7]["rated_movie_ids"],
            {17},
        )

        both = collect_user_history(
            self.path,
            batch_size=1,
            user_ids={7, 17},
            timestamp_cutoff=100,
        )

        self.assertEqual(
            both[7],
            result[7],
        )

        self.assertEqual(
            both[17]["ratings"],
            [],
        )


if __name__ == "__main__":
    main()
