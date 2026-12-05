"""проверка отбора и ранжирования без утечки будущих оценок"""

import csv
import tempfile
import unittest
from datetime import (
    UTC,
    datetime,
)
from pathlib import Path
from typing import cast

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from movie_assistant.datasets.ranking import (
    Window,
    build_window,
    load_ratings,
)
from movie_assistant.evaluation.ranking import (
    cohort,
    summarize_window,
)
from movie_assistant.models.reranking import (
    FEATURES,
    RankerScorer,
    fit_model,
    labels,
    pair_pool,
    rank_users,
    top_five,
    train_models,
)
from scripts.recommend_ranker import recommend


YEAR_2020 = int(
    datetime(
        2020,
        1,
        1,
        tzinfo=UTC,
    ).timestamp()
)

YEAR_2021 = int(
    datetime(
        2021,
        1,
        1,
        tzinfo=UTC,
    ).timestamp()
)


class RankingChecks(unittest.TestCase):
    def setUp(self) -> None:

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.folder = Path(self.temp.name)
        self.ratings_path = self.folder / "ratings.csv"
        self.movies_path = self.folder / "movies.csv"
        self.model_path = self.folder / "ranker.cbm"

        self._write_movies()
        self.original_rows = self._ratings()
        self._write_ratings(self.original_rows)

    def _write_movies(self) -> None:

        with self.movies_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["movieId", "title", "genres"])

            for movie_id in range(1, 16):
                if movie_id <= 5:
                    genres = "Drama"
                elif movie_id <= 10:
                    genres = "Comedy"
                elif movie_id <= 14:
                    genres = "Drama|Comedy"
                else:
                    genres = "Sci-Fi"

                writer.writerow(
                    [movie_id, f"Film {movie_id} ({1989 + movie_id})", genres]
                )

    @staticmethod
    def _ratings() -> list[list[int | float]]:

        recent_2019 = YEAR_2020 - 70 * 86400
        older_2019 = YEAR_2020 - 200 * 86400

        rows: list[list[int | float]] = [
            [1, 1, 5.0, older_2019],
            [1, 3, 2.0, recent_2019],
            [2, 1, 4.0, older_2019],
            [2, 2, 5.0, recent_2019],
            [2, 4, 5.0, recent_2019],
            [2, 5, 4.0, recent_2019],
            [2, 6, 3.0, recent_2019],
            [2, 7, 5.0, recent_2019],
            [3, 1, 4.0, older_2019],
            [3, 2, 4.0, recent_2019],
            [3, 3, 5.0, recent_2019],
            [3, 4, 3.0, recent_2019],
            [3, 5, 5.0, recent_2019],
            [3, 6, 4.0, recent_2019],
            [3, 7, 4.0, recent_2019],
            [3, 8, 5.0, recent_2019],
            [3, 9, 4.0, recent_2019],
            [3, 10, 5.0, recent_2019],
            # оценка ровно в полночь уже входит в цели 2020 года
            [1, 2, 5.0, YEAR_2020],
            [1, 15, 5.0, YEAR_2020 + 1],
            [2, 3, 5.0, YEAR_2020 + 100],
            [3, 12, 5.0, YEAR_2020 + 200],
            # с этими оценками все трое активны на начало 2021 года
            [1, 4, 3.0, YEAR_2021 - 30 * 86400],
            [2, 5, 4.0, YEAR_2021 - 30 * 86400],
            [3, 6, 3.0, YEAR_2021 - 30 * 86400],
            [1, 5, 5.0, YEAR_2021 + 1],
            [2, 8, 5.0, YEAR_2021 + 2],
            [3, 11, 5.0, YEAR_2021 + 3],
        ]

        return rows

    def _write_ratings(
            self,
            rows: list[list[int | float]]
    ) -> None:

        with self.ratings_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["userId", "movieId", "rating", "timestamp"])
            writer.writerows(rows)

    def _window(
            self,
            year: int,
            *,
            per_source: int = 8,
            sample: int = 3
    ) -> Window:

        with duckdb.connect() as db:
            load_ratings(
                db,
                self.ratings_path,
            )

            return build_window(
                db,
                self.folder,
                year=year,
                sample=sample,
                per_source=per_source,
                seed=7,
            )

    def test_cutoff_history_seen_movies_and_future_mutation(self) -> None:

        before = self._window(
            2020,
            per_source=12,
        )

        self.assertEqual(
            before.targets[1],
            {2, 15},
        )

        self.assertEqual(
            before.targets[2],
            {3},
        )

        self.assertNotIn(
            1,
            set(before.candidates.loc[before.candidates.uid == 1, "mid"]),
        )

        self.assertNotIn(
            3,
            set(before.candidates.loc[before.candidates.uid == 1, "mid"]),
        )

        row = before.candidates.query("uid == 1 and mid == 2").iloc[0]

        self.assertEqual(
            row.user_activity,
            2,
        )

        self.assertEqual(
            row.user_mean_rating,
            3.5,
        )

        self.assertEqual(
            row.movie_popularity,
            2,
        )

        self.assertEqual(
            row.movie_mean_rating,
            4.5,
        )

        self.assertEqual(
            row.movie_age,
            29,
        )

        self.assertEqual(
            row.days_since_last_rating,
            70,
        )

        self.assertEqual(
            row.genre_affinity,
            1.0,
        )

        shared_genres = before.candidates.query("uid == 1 and mid == 12")

        self.assertEqual(
            len(shared_genres),
            1,
        )

        self.assertEqual(
            shared_genres.iloc[0].genre_affinity,
            0.5,
        )

        # новая оценка в будущем меняет только цели
        # состав кандидатов и их признаки должны остаться прежними
        changed_rows = [
            *self.original_rows,
            [1, 14, 5.0, YEAR_2020 + 20 * 86400],
        ]

        self._write_ratings(changed_rows)

        after = self._window(
            2020,
            per_source=12,
        )

        pd.testing.assert_frame_equal(
            before.candidates,
            after.candidates,
        )

        self.assertEqual(
            before.catalog.ids,
            after.catalog.ids,
        )

        self.assertEqual(
            after.targets[1],
            {2, 14, 15},
        )

    def test_retrieval_miss_keeps_full_target_denominator(self) -> None:

        window = self._window(2020)

        self.assertNotIn(
            15,
            set(window.candidates.loc[window.candidates.uid == 1, "mid"]),
        )

        stats = cohort(window)

        self.assertEqual(
            stats["targets"],
            4,
        )

        self.assertLess(
            stats["positive_rows"],
            stats["targets"],
        )

        class PopularityScorer:
            def scores(
                    self,
                    frame: pd.DataFrame
            ) -> np.ndarray:

                return frame.movie_popularity.to_numpy(dtype=float)

        model = PopularityScorer()

        report, _ = summarize_window(
            window,
            {"ranker": model},
        )

        user_targets = window.targets[1]

        user_candidates = set(
            window.candidates.loc[window.candidates.uid == 1, "mid"]
        )

        expected_recall = len(user_targets & user_candidates) / len(
            user_targets
        )

        recalls = [
            len(
                set(window.candidates.loc[window.candidates.uid == uid, "mid"])
                & targets
            )
            / len(targets)
            for uid, targets in window.targets.items()
            if targets
        ]

        self.assertAlmostEqual(
            expected_recall,
            0.5,
        )

        measured_recall = report["retrieval"]["union"]["mean_recall"]

        assert measured_recall is not None
        self.assertTrue(abs(measured_recall - float(np.mean(recalls))) < 1e-12)

        self.assertEqual(
            report["retrieval"]["union"]["hits"],
            sum(
                len(
                    set(
                        window.candidates.loc[
                            window.candidates.uid == uid, "mid"
                        ]
                    )
                    & targets
                )
                for uid, targets in window.targets.items()
            ),
        )

    def test_top_five_applies_blocks_before_limit_and_tie_breaks(self) -> None:

        frame = pd.DataFrame(
            {
                "mid": [10, 11, 12, 13, 14, 15, 16],
                "movie_popularity": [1, 10, 5, 5, 4, 10, 20],
            }
        )

        scores = np.array([0.9, 0.8, 0.8, 0.8, 0.8, 0.7, 0.7])

        self.assertEqual(
            top_five(
                frame,
                scores,
                {10, 11},
            ),
            [12, 13, 14, 16, 15],
        )

        with self.assertRaises(ValueError):
            top_five(
                frame,
                scores[:-1],
            )

    def test_rank_users_uses_positions_with_arbitrary_duplicate_index(
            self
    ) -> None:

        candidates = pd.DataFrame(
            {
                "uid": [2, 1, 2, 1],
                "mid": [20, 10, 21, 11],
                "movie_popularity": [1, 1, 1, 1],
            },
            index=[9, 2, 9, 2],
        )

        window = cast(
            Window,
            type(
                "TestWindow",
                (),
                {"candidates": candidates},
            )(),
        )

        self.assertEqual(
            rank_users(
                window,
                np.array([0.1, 0.9, 0.8, 0.2]),
            ),
            {
                2: [21, 20],
                1: [10, 11],
            },
        )

    def test_pair_pool_handles_interleaved_users_and_duplicate_index(
            self
    ) -> None:

        candidates = pd.DataFrame(
            {
                "uid": [2, 1, 2, 1, 3],
                "mid": [20, 10, 21, 11, 30],
                "feature": [20, 10, 21, 11, 30],
            },
            index=[7, 7, 3, 3, 7],
        )

        window = cast(
            Window,
            type(
                "TestWindow",
                (),
                {
                    "candidates": candidates,
                    "targets": {
                        1: {10},
                        2: {21},
                        3: set(),
                    },
                },
            )(),
        )

        pool = pair_pool(
            window,
            ["feature"],
        )

        self.assertEqual(
            len(set(pool.get_group_id_hash())),
            2,
        )

        group_hashes = pool.get_group_id_hash()

        self.assertEqual(
            group_hashes[0],
            group_hashes[1],
        )

        self.assertEqual(
            group_hashes[2],
            group_hashes[3],
        )

        self.assertNotEqual(
            group_hashes[0],
            group_hashes[2],
        )

        self.assertEqual(
            pool.get_label().tolist(),
            [1.0, 0.0, 0.0, 1.0],
        )

        self.assertEqual(
            pool.get_features().ravel().tolist(),
            [10.0, 11.0, 20.0, 21.0],
        )

    def test_train_models_search_and_group_ablations(self) -> None:

        train = self._window(2020)
        validation = self._window(2021)

        train_labels = labels(train)
        validation_labels = labels(validation)

        self.assertEqual(
            set(train_labels),
            {0, 1},
        )

        self.assertEqual(
            set(validation_labels),
            {0, 1},
        )

        fitted, report = train_models(
            train,
            validation,
        )

        self.assertEqual(
            set(fitted),
            {"logistic", "catboost", "ranker"},
        )

        self.assertEqual(
            set(report["search"]),
            {"logistic", "catboost", "ranker"},
        )

        self.assertEqual(
            set(report["without_group_ndcg"]),
            {"activity", "movie", "content", "collaborative"},
        )

        self.assertEqual(
            set(report["importance_loss_change"]),
            set(FEATURES),
        )

        ranker = fitted["ranker"]

        self.assertIsInstance(
            ranker,
            RankerScorer,
        )

        for model in fitted.values():
            self.assertEqual(
                model.scores(validation.candidates).shape,
                (len(validation.candidates),),
            )

        assert isinstance(ranker, RankerScorer)
        assert isinstance(ranker.model, CatBoostRanker)

        ranker.model.save_model(str(self.model_path))

    def test_recommend_applies_genre_year_and_exclusion_filters(self) -> None:

        train = self._window(2020)
        validation = self._window(2021)

        ranker = fit_model(
            "ranker",
            4,
            train,
            validation,
            FEATURES,
        )

        assert isinstance(ranker, RankerScorer)

        ranker.model.save_model(str(self.model_path))

        user_frame = train.candidates.loc[train.candidates.uid == 1]

        with self.movies_path.open(
            encoding="utf-8",
            newline="",
        ) as file:
            catalog = {
                int(row["movieId"]): row
                for row in csv.DictReader(file)
            }

        selected_mid = next(
            int(mid)
            for mid in user_frame.mid
            if catalog[int(mid)]["genres"] != ""
        )

        movie = catalog[selected_mid]

        year = int(
            movie["title"].rsplit(
                "(",
                1,
            )[1][:-1]
        )

        required_genre = set(movie["genres"].split("|"))

        all_genres = {
            genre
            for row in catalog.values()
            for genre in row["genres"].split("|")
        }

        forbidden_genres = all_genres - required_genre

        other_candidates = set(
            map(
                int,
                user_frame.mid,
            )
        ) - {selected_mid}

        result = recommend(
            folder=self.folder,
            model_path=self.model_path,
            year=2020,
            user_id=1,
            excluded=other_candidates,
            required=required_genre,
            forbidden=forbidden_genres,
            min_year=year,
            max_year=year,
        )

        self.assertEqual(
            [
                row["movie_id"]
                for row in result["recommendations"]
            ],
            [selected_mid],
        )

        for recommendation in result["recommendations"]:
            self.assertTrue(required_genre <= set(recommendation["genres"]))
            self.assertFalse(forbidden_genres & set(recommendation["genres"]))

            self.assertEqual(
                recommendation["year"],
                year,
            )

        empty = recommend(
            folder=self.folder,
            model_path=self.model_path,
            year=2020,
            user_id=1,
            excluded=set(),
            required={"genre-that-does-not-exist"},
            forbidden=set(),
            min_year=0,
            max_year=9999,
        )

        self.assertEqual(
            empty["recommendations"],
            [],
        )


if __name__ == "__main__":
    unittest.main()
