import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from app import main
from movie_assistant import ROOT
from movie_assistant.selection import load_library


def person(
        **fields
) -> dict:

    return {
        "liked": [],
        "excluded": [],
        "genres": [],
        "blocked_genres": [],
        "min_year": None,
        "max_year": None,
        **fields,
    }


class SelectionTests(TestCase):
    def setUp(self):

        self.db = load_library()

    def test_group_veto_held_by_anyone(self):

        a = person(
            liked=[8844, 862],
            excluded=[129],
            genres=["Приключения"],
        )

        b = person(
            liked=[120],
            blocked_genres=["Комедия"],
            min_year=1996,
            max_year=2019,
        )

        for rule in ("mean", "maximin"):
            result = self.db.recommend(
                [a, b],
                rule,
            )

            self.assertTrue(result)
            ids = [row["movie_id"] for row in result]

            self.assertEqual(
                ids,
                [
                    r["movie_id"]
                    for r in self.db.recommend(
                        [b, a],
                        rule,
                    )
                ],
            )

            self.assertTrue(set(ids).isdisjoint({8844, 862, 120, 129}))

            for row in result:
                self.assertIn(
                    "Приключения",
                    row["genres"],
                )

                self.assertNotIn(
                    "Комедия",
                    row["genres"],
                )

                self.assertTrue(1996 <= row["year"] <= 2019)

                scores = [
                    m["score"]
                    for m in row["members"]
                    if m is not None
                ]

                expected = (
                    sum(scores) / len(scores)
                    if rule == "mean"
                    else min(scores)
                )

                self.assertAlmostEqual(
                    row["score"],
                    expected,
                )

    def test_no_preferences_and_conflicts(self):

        result = self.db.recommend(
            [person()],
            "mean",
        )

        self.assertEqual(
            [r["movie_id"] for r in result],
            sorted(self.db.movies)[:5],
        )

        self.assertTrue(all(
            row["score"] is None
            for row in result
        ))

        self.assertEqual(
            self.db.recommend(
                [
                    person(genres=["Драма"]),
                    person(blocked_genres=["Драма"]),
                ],
                "maximin",
            ),
            [],
        )

        self.assertEqual(
            self.db.recommend(
                [person(excluded=list(self.db.movies))],
                "mean",
            ),
            [],
        )

        for bad in [
            person(liked=[True]),
            person(liked=[-1]),
            person(
                min_year=2001,
                max_year=1990,
            ),
            person(max_year="1990"),
            person(genres=["нет"]),
            person(
                liked=[129],
                excluded=[129],
            ),
            person(
                genres=["Драма"],
                blocked_genres=["Драма"],
            ),
            {},
            None,
        ]:
            with self.assertRaises(ValueError):
                self.db.recommend(
                    [bad],
                    "mean",
                )

        with self.assertRaises(ValueError):
            self.db.recommend(
                [],
                "mean",
            )

    def test_explanation_and_empty_member(self):

        member = person(liked=[862, 8844])

        first = self.db.recommend(
            [member],
            "mean",
        )

        group = self.db.recommend(
            [
                member,
                person(),
            ],
            "maximin",
        )

        self.assertEqual(
            [row["score"] for row in first],
            [row["score"] for row in group],
        )

        row = next(
            r
            for r in first
            if r["movie_id"] == 2000001
        )

        why = row["members"][0]

        self.assertAlmostEqual(
            why["other"],
            (1 + 0.622703) / 2,
            places=6,
        )

        self.assertAlmostEqual(
            row["score"],
            (why["other"] + why["content"]) / 2,
        )

        self.assertTrue(
            0 < sum(v for _, v in why["matches"]) <= why["content"]
        )

        self.assertIsNone(group[0]["members"][1])

    def test_real_id_namespaces(self):

        from datetime import date
        from types import SimpleNamespace

        with TemporaryDirectory() as temp:
            folder = Path(temp)

            (folder / "movies.csv").write_text(
                "movieId,title,genres\n1,A (2001),Drama\n2,B (2010),Drama\n"
            )

            (folder / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n9,1,5,1\n9,2,4,2\n"
            )

            (folder / "links.csv").write_text(
                "movieId,tmdbId\n1,2\n2,1\n3,4\n4,4\n"
            )

            cards = {
                i: SimpleNamespace(
                    title=str(i),
                    release_date=date(
                        2000,
                        1,
                        1,
                    ),
                    genres=["Drama"],
                    overview="",
                )
                for i in (1, 2, 3, 4)
            }

            with patch(
                "movie_assistant.integrations.tmdb_catalog.load_catalog",
                return_value=cards,
            ):
                db = load_library(
                    folder,
                    folder,
                )

                self.assertEqual(
                    db.catalog.ids,
                    [1, 2, 3],
                )

                self.assertEqual(
                    db.catalog.popularity.tolist(),
                    [1, 1, 0],
                )

                self.assertEqual(
                    db.recommend(
                        [person(liked=[1])],
                        "mean",
                    )[0]["movie_id"],
                    2,
                )

                self.assertEqual(
                    len(
                        load_library(
                            None,
                            folder,
                        ).movies
                    ),
                    4,
                )

            self.assertEqual(
                load_library(folder).catalog.ids,
                [1, 2],
            )


class CommandLineTests(TestCase):
    def run_app(
            self,
            *options: str
    ) -> list[dict]:

        with (
            patch(
                "sys.argv",
                ["app.py", *options],
            ),
            patch(
                "sys.stdout",
                new_callable=StringIO,
            ) as output,
        ):
            main()

        return json.loads(output.getvalue())

    def test_search_and_default_selection(self):

        matches = self.run_app(
            "--search",
            "  дЖуМ  ",
        )

        self.assertEqual(
            [
                movie["movie_id"]
                for movie in matches
            ],
            [8844],
        )

        self.assertEqual(
            [
                movie["movie_id"]
                for movie in self.run_app()
            ],
            [62, 105, 120, 129, 155],
        )

    def test_personal_selection(self):

        first = self.run_app(
            "--member",
            '{"liked":[862,8844],"excluded":[2000001],"min_year":2000}',
        )[0]

        self.assertEqual(
            first["movie_id"],
            129,
        )

        self.assertAlmostEqual(
            first["score"],
            (0.4301234 + 0.7633406) / 2,
            places=6,
        )

    def test_manual_group_selection(self):

        for rule in ("mean", "maximin"):
            with self.subTest(rule=rule):
                results = self.run_app(
                    "--member",
                    '{"liked":[8844,862]}',
                    "--member",
                    '{"liked":[120],"excluded":[129],"genres":["Приключения"]}',
                    "--rule",
                    rule,
                )

                expected = load_library().recommend(
                    [
                        person(liked=[8844, 862]),
                        person(
                            liked=[120],
                            excluded=[129],
                            genres=["Приключения"],
                        ),
                    ],
                    rule,
                )

                self.assertTrue(results)

                self.assertEqual(
                    results,
                    json.loads(json.dumps(expected)),
                )

        self.assertEqual(
            self.run_app(
                "--member",
                '{"genres":["Триллер"]}',
                "--member",
                '{"blocked_genres":["Триллер"]}',
            ),
            [],
        )

    def test_cli_modes_and_start_failure(self):

        for options, folder, cache in [
            ([], None, None),
            (["--movielens"], ROOT / "data", None),
            (["--tmdb", "cache"], None, Path("cache")),
            (["--movielens", "--tmdb", "cache"], ROOT / "data", Path("cache")),
        ]:
            with patch(
                "app.load_library",
                return_value=load_library(),
            ) as load:
                self.run_app(*options)

                load.assert_called_once_with(
                    folder=folder,
                    cache=cache,
                )

        with (
            patch(
                "app.load_library",
                side_effect=OSError("no data"),
            ),
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as failure,
        ):
            self.run_app()

        self.assertEqual(
            failure.exception.code,
            2,
        )

    def test_empty_or_invalid_inputs(self):

        for options in [
            ["--member", '{"liked":[0]}'],
            ["--member", '{"likes":[862]}'],
            ["--member", "[]"],
            ["--member", "{"],
            ["--member", "{}", "--search", "1995"],
            ["--rule", "median"],
            ["--member", "{}"] * 9,
        ]:
            with (
                self.subTest(options=options),
                patch("sys.stderr"),
                self.assertRaises(SystemExit) as failure,
            ):
                self.run_app(*options)

            self.assertEqual(
                failure.exception.code,
                2,
            )

        with (
            patch(
                "movie_assistant.integrations.tmdb_catalog.load_catalog",
                return_value={},
            ),
            self.assertRaises(ValueError),
        ):
            load_library(cache=Path("empty"))

        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "movies.csv").write_text("movieId,title,genres\n")

            (path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
            )

            with self.assertRaises(ValueError):
                load_library(folder=path)
