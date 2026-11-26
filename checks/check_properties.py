"""сверка алгоритмов с прямым расчётом на примерах из Hypothesis"""

from math import (
    log2,
    sqrt,
)
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)

from hypothesis import (
    given,
    settings,
    strategies as st,
)

from movie_assistant.datasets.data import (
    TEST_START,
    VALIDATION_START,
)
from movie_assistant.evaluation.metrics import (
    compute_brier_score,
    compute_dcg_k,
    compute_hits_k,
    compute_ndcg_k,
    compute_recall_k,
)
from movie_assistant.datasets.rating_stats import (
    add_validation_stats,
    calc_stats_by_period,
)
from movie_assistant.models.recommendations import (
    collect_neighbors_by_user,
    generate_top_K_recommendations,
    score_neighbors,
    sort_movies_by_ratings_count,
)
from movie_assistant.schemas import (
    KnnIndex,
    StatsByMovie,
)


PROPERTY_SETTINGS = settings(
    max_examples=35,
    deadline=None,
    database=None,
    derandomize=True,
)


class PropertyTests(TestCase):
    @PROPERTY_SETTINGS
    @given(
        histories=st.dictionaries(
            st.integers(
                min_value=0,
                max_value=8,
            ),
            st.sets(
                st.integers(
                    min_value=0,
                    max_value=10,
                ),
                max_size=7,
            ),
            max_size=6,
        ),
        requested=st.sets(
            st.integers(
                min_value=0,
                max_value=8,
            ),
            max_size=6,
        ),
        extra_ratings=st.dictionaries(
            st.integers(
                min_value=0,
                max_value=8,
            ),
            st.sets(
                st.integers(
                    min_value=0,
                    max_value=10,
                ),
                max_size=5,
            ),
            max_size=6,
        ),
        max_k=st.integers(
            min_value=1,
            max_value=5,
        ),
    )
    def test_grouped_neighbors_match_pairwise_reference(
            self,
            histories,
            requested,
            extra_ratings,
            max_k
    ):

        users_by_movie: dict[int, set[int]] = {}

        for user_id, movie_ids in histories.items():
            for movie_id in movie_ids:
                users_by_movie.setdefault(movie_id, set()).add(user_id)

        index: KnnIndex = {
            "users_by_movie": users_by_movie,
            "movies_by_user": histories,
        }

        rated = {
            user_id: histories.get(user_id, set())
            | extra_ratings.get(user_id, set())
            for user_id in requested
        }

        actual = collect_neighbors_by_user(
            index,
            rated,
            max_k,
        )

        expected = {user_id: {} for user_id in rated}

        for user_id, user_movies in rated.items():
            for source_id in histories.get(user_id, set()):
                source_users = users_by_movie[source_id]

                candidates = (
                    set().union(
                        *(
                            histories[neighbor_user]
                            for neighbor_user in source_users
                        )
                    )
                    - user_movies
                    - {source_id}
                )

                scored = []

                for candidate_id in candidates:
                    candidate_users = users_by_movie[candidate_id]

                    common_users = sum(
                        1
                        for neighbor_user in source_users
                        if candidate_id in histories[neighbor_user]
                    )

                    similarity = common_users / sqrt(
                        len(source_users) * len(candidate_users)
                    )

                    scored.append((candidate_id, similarity))

                expected[user_id][source_id] = sorted(
                    scored,
                    key=lambda pair: (-pair[1], pair[0]),
                )[:max_k]

        self.assertEqual(
            actual.keys(),
            expected.keys(),
        )

        for user_id in expected:
            self.assertEqual(
                actual[user_id].keys(),
                expected[user_id].keys(),
            )

            for source_id, expected_neighbors in expected[user_id].items():
                actual_neighbors = actual[user_id][source_id]

                self.assertEqual(
                    [
                        movie_id
                        for movie_id, _ in actual_neighbors
                    ],
                    [
                        movie_id
                        for movie_id, _ in expected_neighbors
                    ],
                )

                for (_, actual_score), (_, expected_score) in zip(
                    actual_neighbors,
                    expected_neighbors,
                ):
                    self.assertAlmostEqual(
                        actual_score,
                        expected_score,
                    )

    @PROPERTY_SETTINGS
    @given(
        ratings=st.dictionaries(
            st.integers(
                min_value=0,
                max_value=20,
            ),
            st.integers(
                min_value=0,
                max_value=8,
            ),
            min_size=1,
            max_size=8,
        ),
        requested=st.sets(
            st.integers(
                min_value=0,
                max_value=20,
            ),
            max_size=12,
        ),
        k=st.integers(
            min_value=1,
            max_value=10,
        ),
    )
    def test_popularity_order_and_top_k_match_repeated_selection(
            self,
            ratings,
            requested,
            k
    ):

        remaining = dict(ratings)
        expected_order = []

        while remaining:
            best_id = min(
                remaining,
                key=lambda movie_id: (-remaining[movie_id], movie_id),
            )

            expected_order.append(best_id)
            del remaining[best_id]

        self.assertEqual(
            sort_movies_by_ratings_count(ratings),
            expected_order,
        )

        expected_recommendations = [
            movie_id
            for movie_id in expected_order
            if movie_id not in requested
        ][:k]

        self.assertEqual(
            generate_top_K_recommendations(
                expected_order,
                requested,
                k,
            ),
            expected_recommendations,
        )

    @PROPERTY_SETTINGS
    @given(
        neighbors=st.dictionaries(
            st.integers(
                min_value=0,
                max_value=10,
            ),
            st.lists(
                st.tuples(
                    st.integers(
                        min_value=0,
                        max_value=15,
                    ),
                    st.floats(
                        min_value=0.0,
                        max_value=1.0,
                        allow_nan=False,
                    ),
                ),
                max_size=8,
                unique_by=lambda pair: pair[0],
            ),
            max_size=8,
        ),
        k=st.integers(
            min_value=1,
            max_value=8,
        ),
    )
    def test_neighbor_scores_match_independent_sums(
            self,
            neighbors,
            k
    ):

        expected: dict[int, tuple[float, dict[int, float]]] = {}

        for source_id in sorted(neighbors):
            for candidate_id, similarity in neighbors[source_id][:k]:
                total, contributions = expected.get(candidate_id, (0.0, {}))
                contributions[source_id] = similarity
                expected[candidate_id] = (total + similarity, contributions)

        actual = score_neighbors(
            neighbors,
            k,
        )

        self.assertEqual(
            actual.keys(),
            expected.keys(),
        )

        for candidate_id, (score, contributions) in expected.items():
            self.assertAlmostEqual(
                actual[candidate_id]["score"],
                score,
            )

            self.assertEqual(
                actual[candidate_id]["contributions"],
                contributions,
            )

        without_details = score_neighbors(
            neighbors,
            k,
            include_contributions=False,
        )

        for candidate_id, (score, _) in expected.items():
            self.assertAlmostEqual(
                without_details[candidate_id]["score"],
                score,
            )

            self.assertEqual(
                without_details[candidate_id]["contributions"],
                {},
            )

    @PROPERTY_SETTINGS
    @given(
        recommendations=st.lists(
            st.integers(
                min_value=0,
                max_value=20,
            ),
            max_size=12,
            unique=True,
        ),
        targets=st.sets(
            st.integers(
                min_value=0,
                max_value=20,
            ),
            max_size=12,
        ),
        k=st.integers(
            min_value=1,
            max_value=12,
        ),
    )
    def test_ranking_metrics_match_direct_definitions(
            self,
            recommendations,
            targets,
            k
    ):

        recommendations = recommendations[:k]

        hits = sum(
            movie_id in targets
            for movie_id in recommendations
        )

        expected_recall = hits / len(targets) if targets else None

        self.assertEqual(
            compute_hits_k(
                recommendations,
                targets,
            ),
            hits,
        )

        self.assertEqual(
            compute_recall_k(
                hits,
                len(targets),
            ),
            expected_recall,
        )

        expected_dcg = sum(
            1 / log2(rank + 2)
            for rank, movie_id in enumerate(recommendations)
            if movie_id in targets
        )

        self.assertAlmostEqual(
            compute_dcg_k(
                recommendations,
                targets,
            ),
            expected_dcg,
        )

        if not targets:
            self.assertIsNone(
                compute_ndcg_k(
                    recommendations,
                    targets,
                    k,
                )
            )
        else:
            ideal_dcg = sum(
                1 / log2(rank + 2)
                for rank in range(min(len(targets), k))
            )

            ndcg = compute_ndcg_k(
                recommendations,
                targets,
                k,
            )

            if ndcg is None:
                self.fail("при непустых целях NDCG должен быть определён")

            self.assertAlmostEqual(
                ndcg,
                expected_dcg / ideal_dcg,
            )

            self.assertTrue(0 <= ndcg <= 1)
            self.assertTrue(0 <= hits / len(targets) <= 1)

    @PROPERTY_SETTINGS
    @given(
        rows=st.lists(
            st.tuples(
                st.integers(
                    min_value=0,
                    max_value=12,
                ),
                st.sampled_from([1.0, 2.5, 3.5, 4.0, 5.0]),
                st.sampled_from(
                    [
                        VALIDATION_START - 1,
                        VALIDATION_START,
                        VALIDATION_START + 1,
                        TEST_START - 1,
                        TEST_START,
                        TEST_START + 1,
                    ]
                ),
            ),
            max_size=16,
        ),
        batch_size=st.integers(
            min_value=1,
            max_value=7,
        ),
    )
    def test_period_statistics_match_row_by_row_reference(
            self,
            rows,
            batch_size
    ):

        with TemporaryDirectory() as folder:
            path = Path(folder) / "ratings.csv"
            lines = ["userId,movieId,rating,timestamp"]

            lines.extend(
                f"{user_id},{movie_id},{rating},{timestamp}"
                for user_id, (movie_id, rating, timestamp) in enumerate(rows)
            )

            path.write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )

            actual_periods = calc_stats_by_period(
                str(path),
                batch_size,
            )

            self.assertEqual(
                actual_periods,
                calc_stats_by_period(
                    str(path),
                    len(rows) + 1,
                ),
            )

        expected_periods: list[dict[int, list[float]]] = [
            {},
            {},
            {},
        ]

        for movie_id, rating, timestamp in rows:
            period = (
                0
                if timestamp < VALIDATION_START
                else 1
                if timestamp < TEST_START
                else 2
            )

            totals = expected_periods[period].setdefault(
                movie_id,
                [0.0, 0.0, 0.0, 0.0],
            )

            totals[0] += 1
            totals[1] += rating >= 4.0
            totals[2] += rating
            totals[3] += rating * rating

        self.assertEqual(
            len(actual_periods),
            3,
        )

        for actual, expected in zip(
            actual_periods,
            expected_periods,
        ):
            self.assertEqual(
                actual.keys(),
                expected.keys(),
            )

            for movie_id, (
                count,
                high_count,
                rating_sum,
                squared_sum,
            ) in expected.items():
                stats = actual[movie_id]

                self.assertEqual(
                    stats["movie_ratings_count"],
                    count,
                )

                self.assertEqual(
                    stats["movie_high_ratings_count"],
                    high_count,
                )

                self.assertAlmostEqual(
                    stats["movie_ratings_sum"],
                    rating_sum,
                )

                self.assertAlmostEqual(
                    stats["movie_squared_ratings_sum"],
                    squared_sum,
                )

                self.assertAlmostEqual(
                    stats["movie_ratings_mean"],
                    rating_sum / count,
                )

    def test_invalid_depths_and_incompatible_rating_summaries_raise(self):

        index: KnnIndex = {
            "users_by_movie": {},
            "movies_by_user": {},
        }

        with self.assertRaises(ValueError):
            collect_neighbors_by_user(
                index,
                {},
                0,
            )

        with self.assertRaises(ValueError):
            score_neighbors(
                {},
                0,
            )

        stats: StatsByMovie = {
            "movie_ratings_count": 1,
            "movie_high_ratings_count": 1,
            "movie_ratings_sum": 5.0,
            "movie_squared_ratings_sum": 25.0,
            "movie_ratings_mean": 5.0,
            "rating_threshold": 4.0,
        }

        with self.assertRaises(ValueError):
            compute_brier_score(
                {1: stats},
                0.5,
                rating_threshold=3.0,
            )

        with self.assertRaises(ValueError):
            add_validation_stats(
                {1: stats},
                {
                    2: {
                        **stats,
                        "rating_threshold": 3.0,
                    }
                },
            )

        with self.assertRaises(ValueError):
            same_stats = {1: stats}

            add_validation_stats(
                same_stats,
                same_stats,
            )


if __name__ == "__main__":
    main()
