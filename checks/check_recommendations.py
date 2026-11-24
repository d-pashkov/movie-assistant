from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)
from unittest.mock import patch

from movie_assistant.evaluation import experiments
from movie_assistant.evaluation.experiments import (
    prepare_recommendation_data,
    run_recommendation_experiment,
)
from movie_assistant.evaluation.metrics import (
    compute_hits_k,
    compute_ndcg_k,
    compute_recall_k,
)
from movie_assistant.models.recommendations import (
    generate_top_K_recommendations,
    sort_movies_by_ratings_count,
)


DEMO = """userId,movieId,rating,timestamp
7,10,2.0,1546300799
88,30,1.0,1546300797
88,20,3.0,1546300798
9,30,4.0,1546300799
7,20,4.0,1546300800
7,20,5.0,1546300801
9,10,5.0,1577836799
11,20,5.0,1577836800
"""


class RecommendationTests(TestCase):
    def setUp(self):

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "ratings.csv")

        Path(self.path).write_text(
            DEMO,
            encoding="utf-8",
        )

    def test_batches_and_boundaries(self):

        for size in (1, 2, 8):
            with self.subTest(size=size):
                self.assertEqual(
                    prepare_recommendation_data(
                        self.path,
                        {7, 9, 11},
                        size,
                    ),
                    (
                        {
                            30: 2,
                            10: 1,
                            20: 1,
                        },
                        {
                            7: {10},
                            9: {30},
                            11: set(),
                        },
                        {
                            7: {20},
                            9: {10},
                            11: set(),
                        },
                    ),
                )

    def test_order_and_short_list(self):

        order = sort_movies_by_ratings_count(
            {
                20: 1,
                10: 1,
                30: 2,
            }
        )

        self.assertEqual(
            order,
            [30, 10, 20],
        )

        self.assertEqual(
            generate_top_K_recommendations(
                order,
                {10, 30},
                2,
            ),
            [20],
        )

        self.assertEqual(
            generate_top_K_recommendations(
                order,
                set(),
                2,
            ),
            [30, 10],
        )

    def test_single_read_and_sort(self):

        with (
            patch.object(
                experiments,
                "read_ratings_batches",
                wraps=experiments.read_ratings_batches,
            ) as read,
            patch.object(
                experiments,
                "sort_movies_by_ratings_count",
                wraps=sort_movies_by_ratings_count,
            ) as rank,
        ):
            run_recommendation_experiment(
                self.path,
                user_ids={7, 9, 11},
                K=2,
                batch_size=2,
            )

            read.assert_called_once()
            rank.assert_called_once()

    def test_invalid_cutoff(self):

        for k in (0, -1):
            with self.assertRaises(ValueError):
                generate_top_K_recommendations(
                    [1],
                    set(),
                    k,
                )

            with self.assertRaises(ValueError):
                compute_ndcg_k(
                    [],
                    {1},
                    k,
                )

            with self.assertRaises(ValueError):
                run_recommendation_experiment(
                    self.path,
                    user_ids={7},
                    K=k,
                )

            with self.assertRaises(ValueError):
                experiments.evaluate_recommendations(
                    recommendations_by_user={},
                    rated_movies_by_user={},
                    validation_high_rated_movies_by_user={},
                    movie_popularity={},
                    K=k,
                )

        with self.assertRaises(ValueError):
            compute_ndcg_k(
                [1, 2],
                {1, 2},
                1,
            )

    def test_metrics_and_empty_targets(self):

        self.assertEqual(
            compute_hits_k(
                [30, 20],
                set(),
            ),
            0,
        )

        self.assertIsNone(
            compute_recall_k(
                0,
                0,
            )
        )

        self.assertIsNone(
            compute_ndcg_k(
                [30, 20],
                set(),
                2,
            )
        )

        self.assertEqual(
            compute_recall_k(
                1,
                2,
            ),
            0.5,
        )

        self.assertEqual(
            compute_recall_k(
                0,
                2,
            ),
            0.0,
        )

        ndcg = compute_ndcg_k(
            [30],
            {30, 20},
            2,
        )

        if ndcg is None:
            self.fail("Есть две цели, поэтому NDCG должен быть определён")

        self.assertAlmostEqual(
            ndcg,
            1 / (1 + 1 / log2(3)),
        )

    def test_demo_mean(self):

        report = run_recommendation_experiment(
            self.path,
            user_ids={7, 9, 11},
            K=2,
            batch_size=2,
        )

        self.assertEqual(
            report["evaluated_users_count"],
            2,
        )

        self.assertEqual(
            report["total_hits_count"],
            2,
        )

        self.assertEqual(
            report["total_targets_before_filtering"],
            2,
        )

        self.assertEqual(
            report["total_targets_count"],
            2,
        )

        self.assertEqual(
            report["users"][11]["recommendations"],
            [30, 10],
        )

        self.assertEqual(
            report["mean_recall"],
            1.0,
        )

        ndcg = report["mean_ndcg"]

        if ndcg is None:
            self.fail("Есть два пользователя с целями")

        self.assertAlmostEqual(
            ndcg,
            (1 + 1 / log2(3)) / 2,
        )

    def test_catalog_and_prior_ratings(self):

        Path(self.path).write_text(
            DEMO + "7,999,5.0,1546300801\n7,10,5.0,1546300801\n"
        )

        report = run_recommendation_experiment(
            self.path,
            user_ids={7},
            K=2,
            batch_size=1,
        )

        self.assertEqual(
            report["total_targets_before_filtering"],
            2,
        )

        self.assertEqual(
            report["total_targets_count"],
            1,
        )

        row = report["users"][7]

        self.assertEqual(
            row["targets_count"],
            1,
        )

        self.assertEqual(
            row["recall"],
            1.0,
        )

    def test_zero_counts_in_mean(self):

        report = run_recommendation_experiment(
            self.path,
            user_ids={7, 9},
            K=1,
            batch_size=1,
        )

        self.assertEqual(
            report["users"][7]["recall"],
            0.0,
        )

        self.assertEqual(
            report["mean_recall"],
            0.5,
        )

        self.assertEqual(
            report["mean_ndcg"],
            0.5,
        )

    def test_no_evaluable_users(self):

        report = run_recommendation_experiment(
            self.path,
            user_ids={11},
            K=2,
        )

        self.assertIsNone(report["mean_recall"])
        self.assertIsNone(report["mean_ndcg"])

    def test_empty_group(self):

        report = run_recommendation_experiment(
            self.path,
            user_ids=set(),
            K=2,
        )

        self.assertEqual(
            report["users"],
            {},
        )

        self.assertIsNone(report["mean_recall"])
        self.assertIsNone(report["mean_ndcg"])

    def test_late_train_and_ignored_test(self):

        path = Path(self.path)
        path.write_text(DEMO + "7,999,4.0,1546300800\n88,999,2.0,1546300799\n")

        report = run_recommendation_experiment(
            self.path,
            user_ids={7},
            K=2,
            batch_size=1,
        )

        self.assertEqual(
            report["users"][7]["targets_count"],
            2,
        )

        path.write_text(path.read_text() + "7,30,5.0,1577836800\n")

        self.assertEqual(
            report,
            run_recommendation_experiment(
                self.path,
                user_ids={7},
                K=2,
                batch_size=8,
            ),
        )


if __name__ == "__main__":
    main()
