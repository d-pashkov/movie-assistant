import json
from itertools import permutations
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from hypothesis import (
    given,
    settings,
    strategies as st,
)

from movie_assistant.datasets.data import (
    TEST_START,
    VALIDATION_START,
)
from movie_assistant.models.hybrid import (
    Ranking,
    audience_matrix,
    blend,
    group_scores,
    similarities,
)
from movie_assistant.datasets.snapshot import prepare_snapshot
from movie_assistant.evaluation.hybrid_experiment import compare_models
from scripts.compare_hybrid import (
    run,
    select_weight,
    summarize,
)


class HybridTests(TestCase):
    def test_audiences_and_duplicates(self):

        matrix = audience_matrix(
            np.array([0, 0, 0, 1, 1, 2]),
            np.array([3, 5, 5, 3, 6, 8]),
            4,
        )

        scores = similarities(
            matrix,
            [0],
        )

        np.testing.assert_allclose(
            scores,
            [1, 0.5, 0, np.nan],
        )

        np.testing.assert_allclose(
            similarities(
                matrix,
                [0, 1],
            ),
            [sqrt(3) / 2, sqrt(3) / 2, 0, np.nan],
        )

        self.assertTrue(
            np.isnan(
                similarities(
                    matrix,
                    [3],
                )
            ).all()
        )

        self.assertTrue(
            np.isnan(
                similarities(
                    matrix,
                    [],
                )
            ).all()
        )

    def test_missing_is_neither_zero_nor_a_bonus(self):

        left = np.array([1.0, 0.0, 0.9, np.nan, np.nan])
        right = np.array([0.6, 0.2, np.nan, 0.1, np.nan])

        np.testing.assert_allclose(
            blend(
                left,
                right,
                0.25,
            ),
            [0.7, 0.15, 0.45, 1.9 / 12 + 0.075, np.nan],
        )

        for weight, expected in [(0, right), (1, left)]:
            np.testing.assert_equal(
                blend(
                    left,
                    right,
                    weight,
                ),
                expected,
            )

        np.testing.assert_equal(
            blend(
                left,
                right * np.nan,
                0.5,
            ),
            left,
        )

        np.testing.assert_equal(
            blend(
                left * np.nan,
                right,
                0.5,
            ),
            right,
        )

        for weight in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                blend(
                    left,
                    right,
                    weight,
                )

    def test_mean_and_maximin(self):

        members = [
            np.array([5.0, 4.0, np.nan]),
            np.array([5.0, 4.0, 1.0]),
            np.array([3.0, 4.0, np.nan]),
        ]

        for order in permutations(members):
            np.testing.assert_allclose(
                group_scores(
                    list(order),
                    "mean",
                ),
                [13 / 3, 4, 1],
            )

            np.testing.assert_equal(
                group_scores(
                    list(order),
                    "maximin",
                ),
                [3, 4, 1],
            )

        np.testing.assert_equal(
            group_scores(
                [members[0]],
                "mean",
            ),
            members[0],
        )

        with self.assertRaises(ValueError):
            group_scores(
                [],
                "mean",
            )

    @settings(
        max_examples=100,
        derandomize=True,
        database=None,
        deadline=None,
    )
    @given(
        st.lists(
            st.tuples(
                st.integers(
                    0,
                    4,
                ),
                st.one_of(
                    st.none(),
                    st.integers(
                        -2,
                        5,
                    ),
                ),
                st.booleans(),
            ),
            max_size=100,
        ),
        st.integers(
            1,
            12,
        ),
    )
    def test_top_matches_full_sort(
            self,
            rows,
            limit
    ):

        ids = list(range(len(rows)))

        ranking = Ranking(
            ids,
            np.array(
                [n for n, _, _ in rows],
                dtype=np.int64,
            ),
        )

        scores = np.array(
            [s for _, s, _ in rows],
            dtype=float,
        )

        banned = {
            i
            for i in ids
            if rows[i][2]
        }

        expected = sorted(
            set(ids) - banned,
            key=lambda i: (
                rows[i][1] is None,
                -(rows[i][1] or 0),
                -rows[i][0],
                i,
            ),
        )[:limit]

        self.assertEqual(
            ranking.top(
                scores,
                banned,
                limit,
            ),
            expected,
        )

    def test_invalid_ranking(self):

        with self.assertRaises(ValueError):
            Ranking(
                [1, 1],
                np.array([0, 1]),
            )

        with self.assertRaises(ValueError):
            Ranking(
                [1],
                np.array([0]),
            ).top(
                np.array([1.0]),
                set(),
                0,
            )


class SnapshotTests(TestCase):
    def setUp(self):

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

        (self.folder / "movies.csv").write_text(
            "movieId,title,genres\n1,A (1990),Drama\n2,B (2017),Drama\n3,C (2018),Comedy\n"
            "4,D (2019),Drama\n5,E,(no genres listed)\n6,F (1990),Drama\n",
            encoding="utf-8",
        )

        self.file = self.folder / "ratings.csv"

        self.original = (
            "timestamp,movieId,rating,userId\n"
            f"{VALIDATION_START - 1},1,5,1\n1,6,2,1\n1,3,5,3\n2,1,5,3\n"
            f"{VALIDATION_START},2,4,1\n{VALIDATION_START},2,4,1\n{VALIDATION_START},4,5,1\n"
            f"{VALIDATION_START},5,5,1\n{TEST_START},3,5,1\n{TEST_START},4,5,2\n"
        )

        self.file.write_text(self.original)

    def test_shared_candidates_and_original_positions(self):

        for size in (1, 30):
            data = prepare_snapshot(
                self.folder,
                {1, 2, 3},
                VALIDATION_START,
                TEST_START,
                size,
            )

            self.assertEqual(
                data.catalog.ids,
                [1, 2, 3, 6],
            )

            self.assertEqual(
                data.catalog.popularity.tolist(),
                [2, 0, 1, 1],
            )

            self.assertEqual(
                data.rated,
                {
                    1: {1, 6},
                    3: {1, 3},
                },
            )

            self.assertEqual(
                data.future,
                {1: {2, 4, 5}},
            )

            actual = compare_models(
                data,
                (0.25, 0.5),
                2,
            )

            for name, result in actual["all"].items():
                self.assertEqual(
                    result["evaluated_users_count"],
                    1,
                )

                self.assertEqual(
                    result["total_targets_before_filtering"],
                    3,
                )

                self.assertEqual(
                    result["total_targets_count"],
                    1,
                )

                self.assertEqual(
                    result["users"][1]["recommendations"],
                    actual["cold"][name]["users"][1]["recommendations"],
                )

            self.assertAlmostEqual(
                actual["cold"]["popularity"]["mean_ndcg"] or 0,
                0.63092975357,
            )

            self.assertEqual(
                actual["all"]["genres"]["users"][1]["recommendations"],
                [2, 3],
            )

            self.assertEqual(
                summarize(
                    data,
                    actual,
                )["cold"]["genres"]["coverage"],
                1,
            )

    def test_future_cannot_change_training_or_selection(self):

        def calculate():

            data = prepare_snapshot(
                self.folder,
                {1, 3},
                VALIDATION_START,
                TEST_START,
            )

            result = compare_models(
                data,
                (0.2, 0.8),
                1,
            )

            return result, select_weight(
                result["all"],
                (0.8, 0.2),
            )

        baseline = calculate()

        self.file.write_text(self.original + f"{TEST_START},2,5,1\n")

        self.assertEqual(
            baseline,
            calculate(),
        )

        self.file.write_text(
            self.original.replace(
                f"{VALIDATION_START},2,4",
                f"{VALIDATION_START},3,4",
            )
        )

        changed = calculate()

        for key in baseline[0]["all"]:
            self.assertEqual(
                baseline[0]["all"][key]["users"][1]["recommendations"],
                changed[0]["all"][key]["users"][1]["recommendations"],
            )

    def test_end_to_end_and_invalid_periods(self):

        with patch(
            "scripts.compare_hybrid.TEST_USERS",
            (1, 3),
        ):
            report = run(self.folder)

        json.dumps(
            report,
            allow_nan=False,
        )

        self.assertEqual(
            len(report["test"]["all"]),
            4,
        )

        with self.assertRaises(ValueError):
            prepare_snapshot(
                self.folder,
                set(),
                1,
                1,
            )

        data = prepare_snapshot(
            self.folder,
            set(),
            1,
            2,
        )

        with self.assertRaises(ValueError):
            compare_models(
                data,
                (1.0,),
            )

        with self.assertRaises(ValueError):
            select_weight(
                compare_models(
                    data,
                    (0.5,),
                )["all"],
                (0.5,),
            )
