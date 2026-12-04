"""проверка обучения и выдачи на маленьком каталоге за несколько лет"""

import csv
import json
from contextlib import redirect_stdout
from datetime import (
    UTC,
    datetime,
)
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.ranking_experiment import run


class RankingExperimentTests(TestCase):
    def test_five_windows_and_saved_model(self) -> None:

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            output = folder / "result"

            with (folder / "movies.csv").open(
                "w",
                newline="",
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["movieId", "title", "genres"])

                for mid in range(1, 21):
                    writer.writerow(
                        [
                            mid,
                            f"Film {mid} ({1980 + mid})",
                            "Drama" if mid % 2 else "Comedy",
                        ]
                    )

            with (folder / "ratings.csv").open(
                "w",
                newline="",
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["userId", "movieId", "rating", "timestamp"])

                for year in range(2017, 2023):
                    stamp = int(
                        datetime(
                            year,
                            12,
                            1,
                            tzinfo=UTC,
                        ).timestamp()
                    )

                    first = year - 2016

                    writer.writerow([1, first, 5, stamp])
                    writer.writerow([2, first + 1, 4, stamp])
                    writer.writerow([3, first + 2, 2, stamp])

            with redirect_stdout(StringIO()):
                result = run(
                    folder,
                    output,
                )

            self.assertEqual(
                json.loads((output / "summary.json").read_text()),
                result,
            )

            self.assertEqual(
                list(result["tests"]),
                ["2020", "2021", "2022"],
            )

            for test in result["tests"].values():
                # третий зритель получает рекомендации даже без высоких оценок
                self.assertEqual(
                    (test["users"], test["with_targets"], test["targets"]),
                    (3, 2, 2),
                )

                self.assertEqual(
                    test["retrieval"]["union"]["mean_recall"],
                    1.0,
                )

                self.assertEqual(
                    test["retrieval"]["union"]["hits"],
                    2,
                )

                self.assertEqual(
                    test["groups"]["all"]["methods"]["ranker"]["positions"],
                    15,
                )

                ranker = test["groups"]["all"]["methods"]["ranker"]

                self.assertEqual(
                    ranker["recall"],
                    ranker["hits"] / 2,
                )

                self.assertEqual(
                    set(test["latency_ms"]),
                    {"retrieval_and_features", "ranker_and_sort", "combined"},
                )

            self.assertTrue((output / "ranker.cbm").is_file())
