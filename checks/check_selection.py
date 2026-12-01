import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from app import main
from movie_assistant import ROOT
from movie_assistant.selection import load_library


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
