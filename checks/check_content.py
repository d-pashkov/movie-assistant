from copy import deepcopy
from math import (
    hypot,
    log,
    sqrt,
)
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import content_demo

from movie_assistant.datasets.content_data import build_content_index
from movie_assistant.models.content_recommendations import (
    build_content_profile,
    score_content_candidates,
)


class ContentTests(TestCase):
    def test_empty_and_unknown_movies(self):

        index = build_content_index(
            {
                1: [],
                2: ["A"],
            },
            {3: "вне каталога"},
        )

        self.assertNotIn(
            3,
            index.vectors_by_movie,
        )

        self.assertEqual(
            build_content_profile(
                set(),
                index,
            ),
            {},
        )

        self.assertEqual(
            build_content_profile(
                {1, 3},
                index,
            ),
            {},
        )

        self.assertEqual(
            score_content_candidates(
                profile={},
                rated_tmdb_ids=set(),
                index=index,
            ),
            {},
        )

        self.assertEqual(
            score_content_candidates(
                profile={"word:нет": 1.0},
                rated_tmdb_ids=set(),
                index=index,
            ),
            {},
        )

    def test_profile_and_exclusions(self):

        index = build_content_index(
            {
                1: ["A"],
                2: ["B"],
                3: ["A", "B"],
                4: ["B"],
                5: ["C"],
            },
            {},
        )

        original = deepcopy(index)

        profile = build_content_profile(
            {1, 2, 99},
            index,
        )

        self.assertAlmostEqual(
            hypot(*profile.values()),
            1,
        )

        self.assertAlmostEqual(
            profile["genre:A"],
            1 / sqrt(2),
        )

        scores = score_content_candidates(
            profile,
            rated_tmdb_ids={1, 2, 4},
            index=index,
        )

        self.assertEqual(
            set(scores),
            {3},
        )

        # для IDF учитываем весь каталог, где A есть в 2 карточках, B — в 3
        a = 1 + log(6 / 3)
        b = 1 + log(6 / 4)

        self.assertAlmostEqual(
            scores[3],
            (a + b)
            / (
                sqrt(2)
                * hypot(
                    a,
                    b,
                )
            ),
        )

        self.assertEqual(
            score_content_candidates(
                profile,
                rated_tmdb_ids={1, 2, 3, 4},
                index=index,
            ),
            {},
        )

        self.assertEqual(
            index,
            original,
        )

    def test_against_direct_dot_products(self):

        index = build_content_index(
            {
                1: ["A"],
                2: [],
                3: ["A"],
                4: ["B"],
                5: [],
            },
            {
                1: "Лес лес",
                2: "река",
                3: "река лес",
                4: "дом",
                5: "река",
            },
        )

        profile = build_content_profile(
            {1, 2},
            index,
        )

        expected = {}

        for movie_id, vector in index.vectors_by_movie.items():
            score = sum(
                profile.get(key, 0.0) * weight
                for key, weight in vector.items()
            )

            if movie_id not in {1, 2} and score > 0:
                expected[movie_id] = score

        actual = score_content_candidates(
            profile,
            rated_tmdb_ids={1, 2},
            index=index,
        )

        self.assertEqual(
            set(actual),
            {3, 5},
        )

        for movie_id, score in expected.items():
            self.assertAlmostEqual(
                actual[movie_id],
                score,
            )

    def test_demo_checks_values_and_repeated_events(self):

        with (
            TemporaryDirectory() as folder,
            patch.object(
                content_demo,
                "DATA",
                Path(folder),
            ),
        ):
            root = Path(folder)

            (root / "links.csv").write_text(
                "movieId,imdbId,tmdbId\n1,,862\n2,,8844\n11,,9087\n",
                encoding="utf-8",
            )

            (root / "movies.csv").write_text(
                "movieId,title,genres\n1,A,Adventure\n2,B,Fantasy\n11,C,Drama\n",
                encoding="utf-8",
            )

            path = root / "ratings.csv"
            rows = "userId,movieId,rating,timestamp\n62,1,5,1\n62,2,5,2\n62,11,3,3\n"

            path.write_text(
                rows,
                encoding="utf-8",
            )

            self.assertEqual(
                content_demo.prepare_example(),
                content_demo.prepare_example(True),
            )

            _, liked, rated = content_demo.prepare_example(True)

            self.assertEqual(
                liked,
                {862, 8844},
            )

            self.assertEqual(
                rated,
                {862, 8844, 9087},
            )

            for changed in (
                rows.replace(
                    "1,5,1",
                    "1,4,1",
                ),
                rows + "62,1,5,4\n",
            ):
                path.write_text(
                    changed,
                    encoding="utf-8",
                )

                with self.assertRaises(ValueError):
                    content_demo.prepare_example(True)
