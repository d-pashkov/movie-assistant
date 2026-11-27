import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from movie_assistant.evaluation.experiments import evaluate_recommendations
from scripts import validate_knn
from scripts.validate_knn import year_bounds
from movie_assistant.evaluation.temporal_validation import (
    HistorySample,
    history_groups,
    sample_groups,
    weighted_metrics,
)


class TemporalTests(TestCase):
    def test_only_known_users_and_distinct_past_likes(self):

        start, end = year_bounds(2020)

        self.assertEqual(
            end,
            year_bounds(2021)[0],
        )

        self.assertEqual(
            end - start,
            366 * 86400,
        )

        with TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.csv"

            rows = ["userId,movieId,rating,timestamp", "1,10,3,1", "2,10,4,1"]
            rows += [f"3,{i},4,1" for i in range(6)]
            rows += [f"2,10,5,{start - 1}", f"1,20,5,{start}", f"4,20,5,{end}"]

            path.write_text(
                "\n".join(rows),
                encoding="utf-8",
            )

            self.assertEqual(
                history_groups(
                    str(path),
                    start,
                    1,
                ),
                {
                    "cold": {1},
                    "short": {2},
                    "long": {3},
                },
            )

            self.assertEqual(
                history_groups(
                    str(path),
                    end,
                    3,
                )["short"],
                {1, 2},
            )

    def test_sampling_without_replacement(self):

        groups = {
            "short": {42},
            "cold": set(),
            "long": set(range(30)),
        }

        selected = sample_groups(
            groups,
            10,
            123,
        )

        self.assertEqual(
            selected,
            sample_groups(
                dict(reversed(groups.items())),
                10,
                123,
            ),
        )

        self.assertEqual(
            selected["short"],
            HistorySample(
                1,
                {42},
            ),
        )

        self.assertEqual(
            selected["cold"],
            HistorySample(
                0,
                set(),
            ),
        )

        self.assertEqual(
            len(selected["long"].users),
            10,
        )

        self.assertEqual(
            selected["long"].population,
            30,
        )

        with self.assertRaises(ValueError):
            sample_groups(
                groups,
                0,
                123,
            )

    def test_weighted_average_excludes_people_without_targets(self):

        # у зрителей 1 и 2 вес 1, у 3 и 4 вес 9, но у зрителя 4 нет целей
        samples = {
            "cold": HistorySample(
                2,
                {1, 2},
            ),
            "long": HistorySample(
                18,
                {3, 4},
            ),
        }

        rated = {
            user: set()
            for user in range(1, 5)
        }

        targets = {
            1: {10},
            2: {10},
            3: {20},
            4: set(),
        }

        catalog = {
            10: 1,
            20: 1,
        }

        base = evaluate_recommendations(
            recommendations_by_user={u: [10] for u in rated},
            rated_movies_by_user=rated,
            validation_high_rated_movies_by_user=targets,
            movie_popularity=catalog,
            K=1,
        )

        knn = evaluate_recommendations(
            recommendations_by_user={u: [20] for u in rated},
            rated_movies_by_user=rated,
            validation_high_rated_movies_by_user=targets,
            movie_popularity=catalog,
            K=1,
        )

        result = weighted_metrics(
            samples,
            base,
            knn,
            seed=7,
            repeats=300,
        )

        self.assertEqual(
            result,
            weighted_metrics(
                samples,
                base,
                knn,
                seed=7,
                repeats=300,
            ),
        )

        for metric in result.values():
            if metric is None or metric["interval_95"] is None:
                self.fail("Ожидался результат с интервалом")

            self.assertAlmostEqual(
                metric["popularity"],
                2 / 11,
            )

            self.assertAlmostEqual(
                metric["knn"],
                9 / 11,
            )

            self.assertAlmostEqual(
                metric["mean_difference"],
                7 / 11,
            )

            self.assertLess(
                metric["interval_95"][0],
                0,
            )

            self.assertGreater(
                metric["interval_95"][1],
                0,
            )

    def test_empty_singleton_and_incompatible_groups(self):

        empty = evaluate_recommendations(
            recommendations_by_user={},
            rated_movies_by_user={},
            validation_high_rated_movies_by_user={},
            movie_popularity={},
            K=1,
        )

        one = evaluate_recommendations(
            recommendations_by_user={1: [1]},
            rated_movies_by_user={1: set()},
            validation_high_rated_movies_by_user={1: {1}},
            movie_popularity={1: 1},
            K=1,
        )

        sample = {
            "a": HistorySample(
                2,
                {1},
            )
        }

        self.assertEqual(
            weighted_metrics(
                {},
                empty,
                empty,
                seed=0,
                repeats=2,
            ),
            {
                "ndcg": None,
                "recall": None,
            },
        )

        metric = weighted_metrics(
            sample,
            one,
            one,
            seed=0,
            repeats=2,
        )["ndcg"]

        if metric is None:
            self.fail("Есть цель")

        self.assertIsNone(metric["interval_95"])

        for groups in (
            {
                "a": HistorySample(
                    0,
                    {1},
                )
            },
            {
                **sample,
                "b": HistorySample(
                    1,
                    {1},
                ),
            },
        ):
            with self.assertRaises(ValueError):
                weighted_metrics(
                    groups,
                    one,
                    one,
                    seed=0,
                    repeats=2,
                )

        with self.assertRaises(ValueError):
            weighted_metrics(
                sample,
                one,
                empty,
                seed=0,
                repeats=2,
            )

        with self.assertRaises(ValueError):
            weighted_metrics(
                sample,
                one,
                one,
                seed=0,
                repeats=1,
            )

        no_target = evaluate_recommendations(
            recommendations_by_user={1: []},
            rated_movies_by_user={1: set()},
            validation_high_rated_movies_by_user={1: set()},
            movie_popularity={},
            K=1,
        )

        with self.assertRaises(ValueError):
            weighted_metrics(
                sample,
                one,
                no_target,
                seed=0,
                repeats=2,
            )

        one["users"][1]["recall"] = None

        with self.assertRaises(ValueError):
            weighted_metrics(
                sample,
                one,
                one,
                seed=0,
                repeats=2,
            )

    def test_three_windows_and_private_outputs(self):

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()

            rows = ["userId,movieId,rating,timestamp", "1,10,5,1", "2,20,3,1"]

            rows += [
                f"1,20,5,{year_bounds(2020)[0]}",
                f"3,30,5,{year_bounds(2021)[0]}",
            ]

            (root / "data/ratings.csv").write_text(
                "\n".join(rows),
                encoding="utf-8",
            )

            with (
                patch.object(
                    validate_knn,
                    "ROOT",
                    root,
                ),
                redirect_stdout(StringIO()),
            ):
                validate_knn.main()

            (path,) = (root / "results/temporal").glob("*.json")
            data = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(
                [
                    fold["year"]
                    for fold in data["folds"]
                ],
                [2020, 2021, 2022],
            )

            self.assertEqual(
                [
                    sum(fold["population"].values())
                    for fold in data["folds"]
                ],
                [2, 2, 3],
            )

            self.assertEqual(
                data["folds"][0]["weighted"]["ndcg"]["knn"],
                1.0,
            )

            self.assertIsNone(data["folds"][1]["weighted"]["recall"])

            self.assertNotIn(
                '"users"',
                path.read_text(encoding="utf-8"),
            )

            with self.assertRaises(ValueError):
                validate_knn.save_folds(
                    [],
                    root,
                )
