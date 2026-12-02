"""проверка SQL на граничных случаях и сверка результатов DuckDB с pandas"""

import csv
import tempfile
from unittest import TestCase
from datetime import (
    datetime,
    timezone,
)
from pathlib import Path

from movie_assistant.datasets.analytics import run_query
from scripts.sql_report import build_report


class AnalyticsTests(TestCase):
    def test_sql_and_benchmark(self) -> None:

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ratings = root / "ratings.csv"
            movies = root / "movies.csv"

            rows = [
                [1, 10, 4.0, 1577836799],
                [1, 10, 4.0, 1577836799],  # повтор считаем ещё одной оценкой
                [1, 11, 5.0, 1577836800],  # границу в историю не включаем
                [2, 10, 2.0, 1577836800],
                [2, 12, 3.0, 1609459200],
                [4, 10, 2.0, 1609459200],
                [4, 10, 5.0, 1609459200],
                [4, 11, 5.0, 1609459200],
                [
                    "",
                    12,
                    5.0,
                    1609459201,
                ],  # без ID зрителя нельзя выбрать его последнюю оценку
                [3, 13, "", 1609459202],  # пустую оценку пропускаем
            ]

            with ratings.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["userId", "movieId", "rating", "timestamp"])
                writer.writerows(rows)

            with movies.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["movieId", "title", "genres"])

                writer.writerows(
                    [
                        [10, "Ten", "Drama|Comedy"],
                        [11, "Eleven", "Drama"],
                        [12, "Twelve", "Comedy"],
                        [13, "Thirteen", "(no genres listed)"],
                    ]
                )

            popular = run_query(
                "popularity",
                str(ratings),
            )

            assert (
                popular[0]["movie_id"] == 10
                and popular[0]["rating_count"] == 5
            )
            assert abs(popular[0]["mean_rating"] - 3.4) < 1e-12

            top = run_query(
                "genre_top10",
                str(ratings),
                movies_path=str(movies),
                min_ratings=2,
            )

            assert [
                (row["genre"], row["movie_id"])
                for row in top
            ] == [
                ("Comedy", 12),
                ("Comedy", 10),
                ("Drama", 11),
                ("Drama", 10),
            ]

            monthly = run_query(
                "monthly",
                str(ratings),
            )

            assert [
                row["month_utc"]
                for row in monthly
            ] == [
                "2019-12",
                "2020-01",
                "2021-01",
            ]
            assert sum(
                row["rating_count"]
                for row in monthly
            ) == 9

            self.assertEqual(
                [
                    row["active_users"]
                    for row in monthly
                ],
                [1, 2, 2],
            )

            features = run_query(
                "cutoff_features",
                str(ratings),
                cutoff=1577836800,
            )

            feature_counts = {
                (row["entity_type"], row["entity_id"]): row["rating_count"]
                for row in features
            }

            assert feature_counts[("movie", 10)] == 2
            assert feature_counts[("user", 1)] == 2

            latest = run_query(
                "latest_by_user",
                str(ratings),
            )

            by_user = {
                row["user_id"]: row
                for row in latest
            }

            assert (by_user[1]["movie_id"], by_user[1]["rating"]) == (11, 5.0)
            assert (by_user[2]["movie_id"], by_user[2]["unix_seconds"]) == (
                12,
                1609459200,
            )
            assert (by_user[4]["movie_id"], by_user[4]["rating"]) == (10, 5.0)

            assert (
                datetime.fromtimestamp(
                    1577836799,
                    timezone.utc,
                ).strftime("%Y-%m")
                == "2019-12"
            )

            report = build_report(
                str(ratings),
                str(movies),
                1577836800,
                2,
            )

            self.assertTrue(report["benchmark"]["results_match"])

            self.assertEqual(
                report["cutoff_feature_entity_counts"],
                {
                    "user": 1,
                    "movie": 1,
                },
            )

            self.assertEqual(
                report["latest_ratings_by_user_count"],
                3,
            )

            self.assertNotIn(
                "user_id",
                str(report),
            )

            with self.assertRaises(ValueError):
                run_query(
                    "genre_top10",
                    str(ratings),
                )

            with self.assertRaises(ValueError):
                run_query(
                    "unknown",
                    str(ratings),
                )
