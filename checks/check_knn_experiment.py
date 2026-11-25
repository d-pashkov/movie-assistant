from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from movie_assistant.evaluation import experiments
from movie_assistant.evaluation.experiments import (
    update_knn_index,
    prepare_recommendation_data,
    evaluate_recommendations,
    run_recommendation_experiment,
    run_knn_experiment,
)
from movie_assistant.models.recommendations import find_movie_k_neighbors
from movie_assistant.schemas import KnnIndex


RATINGS = (
    Path(__file__).resolve().parents[1] / "examples/knn_ratings.csv"
).read_text(encoding="utf-8")


class KnnExperimentTests(TestCase):
    def setUp(self):

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "ratings.csv")

        Path(self.path).write_text(
            RATINGS,
            encoding="utf-8",
        )

    def test_update_knn_index(self):

        index: KnnIndex = {
            "users_by_movie": {},
            "movies_by_user": {},
        }

        update_knn_index(
            index,
            iter([(2, 50), (1, 50)]),
        )

        update_knn_index(
            index,
            [(2, 50), (2, 60)],
        )

        update_knn_index(
            index,
            [],
        )

        self.assertEqual(
            index["users_by_movie"],
            {
                50: {1, 2},
                60: {2},
            },
        )

        self.assertEqual(
            index["movies_by_user"],
            {
                1: {50},
                2: {50, 60},
            },
        )

    def test_history_and_popularity(self):

        with patch.object(
            experiments,
            "update_knn_index",
        ) as update:
            baseline = prepare_recommendation_data(
                self.path,
                {7, 9},
                2,
            )

            update.assert_not_called()

        for batch_size in (1, 2, 22):
            with self.subTest(batch_size=batch_size):
                index: KnnIndex = {
                    "users_by_movie": {},
                    "movies_by_user": {},
                }

                data = prepare_recommendation_data(
                    self.path,
                    {7, 9},
                    batch_size,
                    index=index,
                )

                self.assertEqual(
                    data,
                    baseline,
                )

                popularity, rated, future = data

                self.assertIs(
                    data.movie_popularity,
                    popularity,
                )

                self.assertIs(
                    data.rated_movies_by_user,
                    rated,
                )

                self.assertIs(
                    data.future_high_rated_movies_by_user,
                    future,
                )

                self.assertEqual(
                    sum(popularity.values()),
                    20,
                )

                self.assertEqual(
                    popularity[50],
                    3,
                )

                self.assertEqual(
                    rated,
                    {
                        7: {10, 20, 30},
                        9: set(),
                    },
                )

                self.assertEqual(
                    future,
                    {
                        7: {60},
                        9: set(),
                    },
                )

                self.assertEqual(
                    index["movies_by_user"][7],
                    {10, 20},
                )

                self.assertEqual(
                    index["users_by_movie"][50],
                    {1, 2},
                )

                self.assertNotIn(
                    70,
                    index["users_by_movie"],
                )

                for side in (index["users_by_movie"], index["movies_by_user"]):
                    self.assertEqual(
                        sum(
                            map(
                                len,
                                side.values(),
                            )
                        ),
                        15,
                    )

    def test_custom_boundaries_and_column_order(self):

        Path(self.path).write_text(
            "movieId,timestamp,userId,rating\n"
            "10,99,7,4.0\n20,100,7,4.0\n30,199,7,5.0\n40,200,7,5.0\n"
            "20,99,3,5.0\n10,98,3,5.0\n",
            encoding="utf-8",
        )

        result = run_knn_experiment(
            self.path,
            user_ids={7},
            k=2,
            K=4,
            batch_size=1,
            history_end=100,
            evaluation_end=200,
        )

        self.assertEqual(
            result["details"][7]["liked_count"],
            1,
        )

        self.assertEqual(
            result["report"]["total_targets_before_filtering"],
            2,
        )

        self.assertEqual(
            result["report"]["total_targets_count"],
            1,
        )

        self.assertEqual(
            result["report"]["users"][7]["recommendations"],
            [20],
        )

        self.assertEqual(
            result["report"]["mean_recall"],
            1.0,
        )

    def test_recommendations_and_leaders(self):

        result = run_knn_experiment(
            self.path,
            user_ids={7, 9},
            k=2,
            K=4,
            batch_size=2,
        )

        report = result["report"]

        self.assertEqual(
            report["users"][7]["recommendations"],
            [40, 50, 60, 70],
        )

        self.assertEqual(
            report["users"][9]["recommendations"],
            [20, 10, 30, 50],
        )

        self.assertEqual(
            report["evaluated_users_count"],
            1,
        )

        self.assertEqual(
            report["mean_recall"],
            1.0,
        )

        self.assertEqual(
            report["mean_ndcg"],
            0.5,
        )

        self.assertIsNone(report["users"][9]["recall"])

        self.assertEqual(
            result["details"][9]["leaders"],
            {},
        )

        details = result["details"][7]

        self.assertEqual(
            details["rated_count"],
            3,
        )

        self.assertEqual(
            details["liked_count"],
            2,
        )

        self.assertEqual(
            details["candidates_count"],
            3,
        )

        self.assertEqual(
            details["personal_count"],
            3,
        )

        self.assertEqual(
            list(details["leaders"]),
            [40, 50, 60],
        )

        leader = details["leaders"][40]

        self.assertEqual(
            leader["contributions"],
            {
                10: 1 / sqrt(6),
                20: 2 / sqrt(8),
            },
        )

        self.assertAlmostEqual(
            leader["score"],
            1 / sqrt(6) + 2 / sqrt(8),
        )

    def test_future_changes_only_metrics(self):

        original = run_knn_experiment(
            self.path,
            user_ids={7},
            k=2,
            K=2,
            batch_size=1,
        )

        rows = RATINGS.replace(
            "7,60,5.0",
            "7,40,5.0",
        ).splitlines()

        Path(self.path).write_text(
            "\n".join(
                [
                    rows[0],
                    *reversed(rows[1:]),
                ]
            ),
            encoding="utf-8",
        )

        changed = run_knn_experiment(
            self.path,
            user_ids={7},
            k=2,
            K=2,
            batch_size=22,
        )

        self.assertEqual(
            original["details"],
            changed["details"],
        )

        for result in (original, changed):
            self.assertEqual(
                result["report"]["users"][7]["recommendations"],
                [40, 50],
            )

        self.assertEqual(
            original["report"]["mean_recall"],
            0.0,
        )

        self.assertEqual(
            changed["report"]["mean_recall"],
            1.0,
        )

    def test_empty_group_and_no_targets(self):

        with patch.object(
            experiments,
            "read_ratings_batches",
        ) as read:
            run_knn_experiment(
                self.path,
                user_ids=set(),
                k=2,
                K=4,
            )

            read.assert_not_called()

        for user_ids in (set(), {9}):
            result = run_knn_experiment(
                self.path,
                user_ids,
                k=2,
                K=4,
            )

            self.assertEqual(
                set(result["details"]),
                user_ids,
            )

            self.assertEqual(
                set(result["report"]["users"]),
                user_ids,
            )

            self.assertIsNone(result["report"]["mean_recall"])
            self.assertIsNone(result["report"]["mean_ndcg"])

    def test_common_evaluation(self):

        future = {
            7: {10, 50, 80},
            9: {40},
            11: set(),
        }

        report = evaluate_recommendations(
            recommendations_by_user={
                7: [50],
                9: [],
                11: [40],
            },
            rated_movies_by_user={
                7: {10},
                9: set(),
                11: set(),
            },
            validation_high_rated_movies_by_user=future,
            movie_popularity={
                10: 1,
                40: 2,
                50: 3,
            },
            K=2,
        )

        self.assertEqual(
            future[7],
            {10, 50, 80},
        )

        self.assertEqual(
            report["total_targets_before_filtering"],
            3,
        )

        self.assertEqual(
            report["total_targets_count"],
            2,
        )

        self.assertEqual(
            report["evaluated_users_count"],
            2,
        )

        self.assertEqual(
            report["mean_recall"],
            0.5,
        )

        self.assertEqual(
            report["mean_ndcg"],
            0.5,
        )

    def test_one_read_and_sort(self):

        with (
            patch.object(
                experiments,
                "read_ratings_batches",
                wraps=experiments.read_ratings_batches,
            ) as read,
            patch.object(
                experiments,
                "sort_movies_by_ratings_count",
                wraps=experiments.sort_movies_by_ratings_count,
            ) as sort,
            patch.object(
                experiments,
                "evaluate_recommendations",
                wraps=evaluate_recommendations,
            ) as evaluate,
        ):
            run_knn_experiment(
                self.path,
                user_ids={7, 9},
                k=2,
                K=4,
                batch_size=2,
            )

            read.assert_called_once()
            sort.assert_called_once()

            baseline = run_recommendation_experiment(
                self.path,
                user_ids={7, 9},
                K=4,
                batch_size=2,
            )

            self.assertEqual(
                evaluate.call_count,
                2,
            )

            self.assertEqual(
                baseline["users"][7]["recommendations"],
                [50, 70, 40, 60],
            )

    def test_reject_index_from_another_period(self):

        index: KnnIndex = {
            "users_by_movie": {10: {1}},
            "movies_by_user": {1: {10}},
        }

        with self.assertRaises(ValueError):
            prepare_recommendation_data(
                self.path,
                {7},
                index=index,
            )

    def test_invalid_rankings(self):

        for ranking in ([1, 1], [1, 2, 3], [4], [99]):
            with self.subTest(ranking=ranking), self.assertRaises(ValueError):
                evaluate_recommendations(
                    recommendations_by_user={7: ranking},
                    rated_movies_by_user={7: {4}},
                    validation_high_rated_movies_by_user={7: {1}},
                    movie_popularity={
                        1: 1,
                        2: 1,
                        3: 1,
                        4: 1,
                    },
                    K=2,
                )

    def test_invalid_parameters(self):

        with self.assertRaises(ValueError):
            run_knn_experiment(
                self.path,
                user_ids={7},
                k=2,
                K=4,
                history_end=100,
                evaluation_end=100,
            )

        with self.assertRaises(ValueError):
            run_knn_experiment(
                self.path,
                user_ids={7},
                k=2,
                K=0,
            )

    def test_neighbors_exclude_seen_movies_and_break_ties_by_id(self):

        index: KnnIndex = {
            "users_by_movie": {},
            "movies_by_user": {},
        }

        update_knn_index(
            index,
            [(1, 10), (1, 20), (1, 30), (2, 10), (2, 40)],
        )

        self.assertEqual(
            find_movie_k_neighbors(
                10,
                index,
                {20},
                2,
            ),
            [(30, 1 / sqrt(2)), (40, 1 / sqrt(2))],
        )
