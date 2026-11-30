from contextlib import redirect_stdout
from io import StringIO
from math import (
    hypot,
    fsum,
)
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from movie_assistant.models.embedding_recommendations import (
    build_embedding_profile,
    score_embedding_candidates,
)
from movie_assistant.datasets.embeddings import load_example
from scripts.embeddings_demo import main


class EmbeddingTests(TestCase):
    def test_signed_and_missing(self):

        vectors = {
            i: np.array(
                v,
                dtype=float,
            )
            for i, v in enumerate([(1, 0), (0, 1), (-1, 0), (1, 0)])
        }

        profile = build_embedding_profile(
            {0, 99},
            vectors,
        )

        self.assertEqual(
            score_embedding_candidates(
                profile,
                rated_tmdb_ids={0},
                vectors_by_movie=vectors,
            ),
            {
                1: 0,
                2: -1,
                3: 1,
            },
        )

        self.assertIsNone(
            build_embedding_profile(
                {0, 2},
                vectors,
            )
        )

        self.assertIsNone(
            build_embedding_profile(
                {99},
                vectors,
            )
        )

        self.assertEqual(
            score_embedding_candidates(
                profile=None,
                rated_tmdb_ids=set(),
                vectors_by_movie=vectors,
            ),
            {},
        )

        np.testing.assert_array_equal(
            vectors[0],
            [1, 0],
        )

    def test_independent_cosine(self):

        texts, vectors = load_example()

        self.assertEqual(
            set(texts) - set(vectors),
            {2000002},
        )

        for liked in ({862, 8844}, {8844}):
            sums = [
                fsum(row)
                for row in zip(*(vectors[key] for key in liked))
            ]

            rated = {862, 8844, 9087}

            scores = score_embedding_candidates(
                build_embedding_profile(
                    liked,
                    vectors,
                ),
                rated,
                vectors,
            )

            self.assertEqual(
                scores.keys(),
                vectors.keys() - rated,
            )

            for key, actual in scores.items():
                direct = fsum(
                    x * y
                    for x, y in zip(
                        sums,
                        vectors[key],
                    )
                ) / hypot(*sums)

                self.assertAlmostEqual(
                    actual,
                    direct,
                    places=12,
                )

            self.assertEqual(
                max(
                    scores,
                    key=lambda key: scores[key],
                ),
                2000001,
            )

    def test_three_profiles(self):

        for step, history, expected in [
            ("data", "both", "TF-IDF 45325 0.0"),
            ("profile", "both", "(512,) 1.0"),
            ("scores", "both", "embedding 45325 0.457724"),
            ("scores", "jumanji", "embedding 949 0.426186"),
            ("scores", "empty", "profile: None"),
        ]:
            with (
                patch(
                    "sys.argv",
                    ["demo", step, "--history", history],
                ),
                redirect_stdout(StringIO()) as out,
            ):
                main()

            self.assertIn(
                expected,
                out.getvalue(),
            )

    def test_corrupt_vectors_do_not_reach_ranking(self):

        for rows in ({}, {"1": [0.0] * 512}, {"1": [1.0]}):
            with (
                patch(
                    "movie_assistant.datasets.embeddings.json.loads",
                    side_effect=[
                        {"1": "text"},
                        rows,
                    ],
                ),
                self.assertRaises(ValueError),
            ):
                load_example()

        with (
            patch(
                "sys.argv",
                ["demo", "scores"],
            ),
            patch(
                "scripts.embeddings_demo.score_embedding_candidates",
                return_value={},
            ),
            redirect_stdout(StringIO()),
            self.assertRaises(ValueError),
        ):
            main()
