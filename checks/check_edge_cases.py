from contextlib import redirect_stdout
from io import StringIO
from typing import cast
from unittest import TestCase
from unittest.mock import patch

from scripts import content_demo
import main
from movie_assistant.models.baselines import (
    compute_smoothed_high_rating_probability,
    train,
    validate,
)
from movie_assistant.datasets.catalog import filter_genres
from movie_assistant.evaluation.comparison import summarize_model
from movie_assistant.datasets.content_data import build_content_index
from movie_assistant.evaluation.metrics import (
    compute_brier_score,
    compute_global_rating_mse,
    compute_local_ratings_mse,
)
from movie_assistant.schemas import (
    MovieInfo,
    MovieRatings,
    RatingExperiment,
    RecommendationExperiment,
    StatsByMovie,
)
from movie_assistant.datasets.rating_stats import RatingsBase
from scripts import demo


def rating(
        movie_id: int,
        score: float
) -> MovieRatings:

    return {
        "movie_id": movie_id,
        "rating": score,
        "timestamp": 0,
    }


class EdgeCaseTests(TestCase):
    def test_baselines_reject_empty_training_and_validation_inputs(self):

        with self.assertRaisesRegex(
            ValueError,
            "Для train нужны оценки",
        ):
            train([])

        empty_stats: StatsByMovie = {
            "movie_high_ratings_count": 0,
            "movie_ratings_count": 0,
            "movie_ratings_sum": 0.0,
            "movie_squared_ratings_sum": 0.0,
            "movie_ratings_mean": 0.0,
            "rating_threshold": 4.0,
        }

        with self.assertRaisesRegex(
            ValueError,
            "Для train нужны оценки",
        ):
            train({1: empty_stats})

        with self.assertRaisesRegex(
            ValueError,
            "оценки и веса",
        ):
            validate(
                ratings=[],
                counts={},
                global_p=0.5,
            )

        with self.assertRaisesRegex(
            ValueError,
            "оценки и веса",
        ):
            validate(
                ratings=[
                    rating(
                        1,
                        4.0,
                    )
                ],
                counts={},
                global_p=0.5,
                weights=(),
            )

        with self.assertRaisesRegex(
            ValueError,
            "Для validation нужны оценки",
        ):
            validate(
                ratings={1: empty_stats},
                counts={},
                global_p=0.5,
            )

    def test_smoothed_probability_falls_back_for_missing_or_empty_history(
            self
    ):

        empty_stats: StatsByMovie = {
            "movie_high_ratings_count": 0,
            "movie_ratings_count": 0,
            "movie_ratings_sum": 0.0,
            "movie_squared_ratings_sum": 0.0,
            "movie_ratings_mean": 0.0,
            "rating_threshold": 4.0,
        }

        self.assertEqual(
            compute_smoothed_high_rating_probability(
                {},
                7,
                0.4,
            ),
            0.4,
        )

        self.assertEqual(
            compute_smoothed_high_rating_probability(
                {7: (0, 0)},
                7,
                0.4,
            ),
            0.4,
        )

        self.assertEqual(
            compute_smoothed_high_rating_probability(
                {7: empty_stats},
                7,
                0.4,
            ),
            0.4,
        )

    def test_empty_metrics_and_brier_threshold_validation(self):

        self.assertIsNone(
            compute_global_rating_mse(
                [],
                3.5,
            )
        )

        self.assertIsNone(
            compute_local_ratings_mse(
                test_ratings_base=[],
                stats_by_movies={},
                global_mean_rating=3.5,
            )
        )

        self.assertIsNone(
            compute_brier_score(
                [],
                0.5,
            )
        )

        empty_stats: StatsByMovie = {
            "movie_high_ratings_count": 0,
            "movie_ratings_count": 0,
            "movie_ratings_sum": 0.0,
            "movie_squared_ratings_sum": 0.0,
            "movie_ratings_mean": 0.0,
            "rating_threshold": 4.0,
        }

        self.assertIsNone(
            compute_brier_score(
                {1: empty_stats},
                0.5,
            )
        )

        summary: StatsByMovie = {
            "movie_high_ratings_count": 1,
            "movie_ratings_count": 2,
            "movie_ratings_sum": 7.0,
            "movie_squared_ratings_sum": 25.0,
            "movie_ratings_mean": 3.5,
            "rating_threshold": 4.0,
        }

        self.assertEqual(
            compute_brier_score(
                cast(
                    RatingsBase,
                    {
                        1: {
                            **summary,
                            "movie_ratings_arr": [4.0, 3.0],
                        }
                    },
                ),
                0.5,
            ),
            0.25,
        )

        with self.assertRaisesRegex(
            ValueError,
            "пересчитать статистику",
        ):
            compute_brier_score(
                {1: summary},
                0.5,
                rating_threshold=3.0,
            )

    def test_genre_filter_and_model_summary_empty_and_invalid_cases(self):

        movies: list[MovieInfo] = [
            {
                "movie_id": 1,
                "title": "A",
                "year": None,
                "genres": ["Comedy"],
            },
            {
                "movie_id": 2,
                "title": "B",
                "year": 2000,
                "genres": ["Drama"],
            },
            {
                "movie_id": 3,
                "title": "C",
                "year": 2001,
                "genres": [],
            },
        ]

        self.assertEqual(
            [
                m["movie_id"]
                for m in filter_genres(
                    movies,
                    "Comedy",
                )
            ],
            [1],
        )

        self.assertEqual(
            filter_genres(
                movies,
                "Unknown",
            ),
            [],
        )

        empty: RecommendationExperiment = {
            "users": {},
            "evaluated_users_count": 0,
            "total_targets_before_filtering": 0,
            "total_targets_count": 0,
            "total_hits_count": 0,
            "mean_recall": None,
            "mean_ndcg": None,
        }

        result = summarize_model(
            report=empty,
            liked_counts_by_user={},
            personal_counts_by_user={},
            K=2,
        )

        self.assertEqual(
            result["groups"]["all"]["users_count"],
            0,
        )

        self.assertIsNone(result["groups"]["all"]["fill_rate"])

        with self.assertRaisesRegex(
            ValueError,
            "K должно быть положительным",
        ):
            summarize_model(
                report=empty,
                liked_counts_by_user={},
                personal_counts_by_user={},
                K=0,
            )

        grouped_report: RecommendationExperiment = {
            **empty,
            "users": {
                1: {
                    "recommendations": [],
                    "targets_count": 0,
                    "hits_count": 0,
                    "recall": None,
                    "ndcg": None,
                },
                2: {
                    "recommendations": [1],
                    "targets_count": 1,
                    "hits_count": 1,
                    "recall": 1.0,
                    "ndcg": 1.0,
                },
                3: {
                    "recommendations": [1],
                    "targets_count": 0,
                    "hits_count": 0,
                    "recall": None,
                    "ndcg": None,
                },
            },
        }

        grouped = summarize_model(
            report=grouped_report,
            liked_counts_by_user={
                1: 0,
                2: 5,
                3: 6,
            },
            personal_counts_by_user={
                1: 0,
                2: 1,
                3: 0,
            },
            K=2,
        )["groups"]

        self.assertEqual(
            (
                grouped["cold"]["users_count"],
                grouped["short"]["evaluated_users_count"],
                grouped["long"]["users_count"],
                grouped["all"]["total_hits_count"],
            ),
            (1, 1, 1, 1),
        )

        invalid: RecommendationExperiment = {
            **empty,
            "users": {
                1: {
                    "recommendations": [],
                    "targets_count": 0,
                    "hits_count": 0,
                    "recall": None,
                    "ndcg": None,
                }
            },
        }

        with self.assertRaisesRegex(
            ValueError,
            "Некорректные счётчики пользователя 1",
        ):
            summarize_model(
                report=invalid,
                liked_counts_by_user={1: -1},
                personal_counts_by_user={1: 0},
                K=2,
            )

        report: RecommendationExperiment = {
            **empty,
            "users": {
                8: {
                    "recommendations": [1],
                    "targets_count": 1,
                    "hits_count": 0,
                    "recall": None,
                    "ndcg": 0.0,
                }
            },
        }

        with self.assertRaisesRegex(
            ValueError,
            "Не рассчитаны метрики пользователя 8",
        ):
            summarize_model(
                report=report,
                liked_counts_by_user={8: 1},
                personal_counts_by_user={8: 0},
                K=2,
            )

    def test_rating_experiment_printer_rounds_values_and_keeps_none(self):

        report: RatingExperiment = {
            "training": {
                "train_rating_count": 3,
                "train_high_rating_count": 1,
                "global_high_rating_probability": 1 / 3,
            },
            "selection": {
                "training_rating_count": 2,
                "validation_rating_count": 1,
                "test_rating_count": 1,
                "validation_brier_by_m": {0.0: 0.123456789123},
                "best_m": 0.0,
            },
            "brier": [
                {
                    "group": "new",
                    "rating_count": 0,
                    "global_brier": None,
                    "movie_brier": None,
                    "smoothed_brier": None,
                }
            ],
            "mse": [
                {
                    "group": "all",
                    "rating_count": 1,
                    "global_mse": 0.25,
                    "local_mse": 0.125,
                },
                {
                    "group": "known",
                    "rating_count": 1,
                    "global_mse": 0.25,
                    "local_mse": 0.125,
                },
            ],
        }

        output = StringIO()

        with redirect_stdout(output):
            main.print_rating_experiment(report)

        self.assertEqual(
            output.getvalue().splitlines(),
            [
                (
                    "{'train_rating_count': 3, 'train_high_rating_count': "
                    "1, 'global_high_rating_probability': 0.333333333}"
                ),
                (
                    "{'training_rating_count': 2, "
                    "'validation_rating_count': 1, 'test_rating_count': "
                    "1, 'validation_brier_by_m': {0.0: 0.123456789}, "
                    "'best_m': 0.0}"
                ),
                (
                    "{'group': 'new', 'rating_count': 0, 'global_brier': "
                    "None, 'movie_brier': None, 'smoothed_brier': None}"
                ),
                (
                    "{'group': 'known', 'rating_count': 1, 'global_mse': "
                    "0.25, 'local_mse': 0.125}"
                ),
                "MSE общей средней: 0.25",
                "MSE по фильму: 0.125",
            ],
        )

    def test_scripts_demo_main_prints_small_local_example(self):

        output = StringIO()

        with redirect_stdout(output):
            demo.main()

        lines = output.getvalue().splitlines()

        self.assertIn(
            "Лучший вес: 100",
            lines,
        )

        self.assertIn(
            "Пользователь 1 → фильмы [30, 20]",
            lines,
        )

        self.assertIn(
            "Пользователь 2 → фильмы [30, 20]",
            lines,
        )

        self.assertIn(
            "Пользователь 3 → фильмы [10, 30]",
            lines,
        )

        self.assertTrue(lines[-1].startswith("Recall@2: 1.0 NDCG@2: "))

        self.assertAlmostEqual(
            float(lines[-1].split()[-1]),
            0.876976585,
        )

    def test_content_demo_main_handles_data_profile_and_empty_scores(self):

        for step, genres, expected in (
            ("data", {1: ["Comedy"]}, ["1 1", "[1] [1]"]),
            (
                "profile",
                {1: ["Comedy"]},
                ["1 1", "[1] [1]", "{'genre:Comedy': 1.0}"],
            ),
            ("scores", {1: []}, ["1 0", "[1] [1]", "{}"]),
            (
                "scores",
                {
                    1: ["Comedy"],
                    9: ["Comedy"],
                },
                [
                    "2 1",
                    "[1] [1]",
                    "{'genre:Comedy': 1.0}",
                    "9 1.0",
                    "{'genre:Comedy': 1.0}",
                ],
            ),
        ):
            index = build_content_index(
                genres,
                {},
            )

            output = StringIO()

            with (
                self.subTest(
                    step=step,
                    genres=genres,
                ),
                patch(
                    "sys.argv",
                    ["content_demo.py", step],
                ),
                patch.object(
                    content_demo,
                    "prepare_example",
                    return_value=(index, {1}, {1}),
                ),
                redirect_stdout(output),
            ):
                content_demo.main()

                self.assertEqual(
                    output.getvalue().splitlines(),
                    expected,
                )
