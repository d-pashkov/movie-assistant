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
