from collections import defaultdict
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from movie_assistant.models import recommendations

from movie_assistant.evaluation.experiments import update_knn_index
from movie_assistant.models.recommendations import (
    group_requested_users_by_movie,
    collect_neighbors_by_user,
    find_movie_k_neighbors,
    score_neighbors,
    score_profile,
)
from movie_assistant.schemas import KnnIndex


class GroupingTests(TestCase):
    def test_index_across_batches(self):

        index: KnnIndex = {
            "users_by_movie": {10: {1}},
            "movies_by_user": {1: {10}},
        }

        update_knn_index(
            index,
            iter([(2, 10), (2, 20)]),
        )

        users_by_movie = index["users_by_movie"]
        movies_by_user = index["movies_by_user"]

        update_knn_index(
            index,
            iter([(2, 10), (7, 10), (7, 30)]),
        )

        self.assertIs(
            index["users_by_movie"],
            users_by_movie,
        )

        self.assertIs(
            index["movies_by_user"],
            movies_by_user,
        )

        self.assertEqual(
            users_by_movie,
            {
                10: {1, 2, 7},
                20: {2},
                30: {7},
            },
        )

        self.assertEqual(
            movies_by_user,
            {
                1: {10},
                2: {10, 20},
                7: {10, 30},
            },
        )

    def test_requested_users_only(self):

        index: KnnIndex = {
            "users_by_movie": defaultdict(set),
            "movies_by_user": defaultdict(set),
        }

        update_knn_index(
            index,
            [(1, 10), (1, 40), (2, 10), (7, 10), (7, 20)],
        )

        original = deepcopy(index)

        groups = group_requested_users_by_movie(
            index,
            iter([2, 7, 9, 7]),
        )

        self.assertEqual(
            groups,
            {
                10: {2, 7},
                20: {7},
            },
        )

        self.assertEqual(
            index,
            original,
        )

        self.assertEqual(
            group_requested_users_by_movie(
                index,
                [],
            ),
            {},
        )

        self.assertEqual(
            group_requested_users_by_movie(
                index,
                [9],
            ),
            {},
        )

        self.assertNotIn(
            9,
            index["movies_by_user"],
        )

    def test_shared_search_and_personal_exclusions(self):

        index: KnnIndex = {
            "users_by_movie": {},
            "movies_by_user": {},
        }

        update_knn_index(
            index,
            [(1, 10), (2, 10), (3, 10), (3, 20), (3, 30), (3, 40), (3, 50)],
        )

        rated = {
            1: {10, 20, 30},
            2: {10, 40},
            9: set(),
        }

        original = deepcopy((index, rated))

        with patch.object(
            recommendations,
            "find_movie_k_neighbors",
            wraps=find_movie_k_neighbors,
        ) as find:
            neighbors = collect_neighbors_by_user(
                index,
                rated,
                2,
            )

        find.assert_called_once_with(
            10,
            index,
            set(),
            5,
        )

        self.assertEqual(
            neighbors[9],
            {},
        )

        self.assertEqual(
            [
                pair[0]
                for pair in neighbors[1][10]
            ],
            [40, 50],
        )

        self.assertEqual(
            [
                pair[0]
                for pair in neighbors[2][10]
            ],
            [20, 30],
        )

        self.assertEqual(
            (index, rated),
            original,
        )

        for user_id in rated:
            liked = index["movies_by_user"].get(user_id, set())

            for k in (1, 2):
                self.assertEqual(
                    score_neighbors(
                        neighbors[user_id],
                        k,
                    ),
                    score_profile(
                        liked,
                        rated[user_id],
                        index,
                        k,
                    ),
                )

    def test_scores_without_contributions(self):

        neighbors = {
            20: [(40, 0.3), (60, 0.7)],
            10: [(40, 0.5), (50, 0.8)],
        }

        for k in (1, 2, 10):
            detailed = score_neighbors(
                neighbors,
                k,
            )

            compact = score_neighbors(
                neighbors,
                k,
                include_contributions=False,
            )

            self.assertEqual(
                detailed.keys(),
                compact.keys(),
            )

            for movie_id, item in detailed.items():
                self.assertTrue(item["contributions"])

                self.assertEqual(
                    compact[movie_id],
                    {
                        "score": item["score"],
                        "contributions": {},
                    },
                )

        with self.assertRaises(ValueError):
            score_neighbors(
                neighbors,
                0,
            )

    def test_empty_and_exhausted_neighbors(self):

        index: KnnIndex = {
            "users_by_movie": {},
            "movies_by_user": {},
        }

        update_knn_index(
            index,
            [(1, 10), (2, 10), (2, 20)],
        )

        self.assertEqual(
            collect_neighbors_by_user(
                index,
                {},
                2,
            ),
            {},
        )

        self.assertEqual(
            collect_neighbors_by_user(
                index,
                {
                    1: {10, 20},
                    9: set(),
                },
                2,
            ),
            {
                1: {10: []},
                9: {},
            },
        )

        with self.assertRaises(ValueError):
            collect_neighbors_by_user(
                index,
                {},
                0,
            )
