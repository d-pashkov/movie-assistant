"""проверка форматирования Python и сохранности данных в ноутбуках"""

import ast
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.format_code import (
    format_source,
    format_file,
    main,
)


class FormatCodeTests(TestCase):
    def test_vertical_style_is_stable(self):

        source = (
            "def score(user_id, movie_id):\n"
            '    return {"id": movie_id, "value": predict(user_id, movie_id)}\n'
        )

        expected = (
            "def score(\n"
            "        user_id,\n"
            "        movie_id\n"
            "):\n\n"
            "    return {\n"
            '        "id": movie_id,\n'
            '        "value": predict(\n'
            "            user_id,\n"
            "            movie_id,\n"
            "        ),\n"
            "    }\n"
        )

        self.assertEqual(
            format_source(source),
            expected,
        )

        self.assertEqual(
            format_source(expected),
            expected,
        )

    def test_signatures_comments_and_literals(self):

        examples = [
            "def f(*args, **kwargs): return g(*args, **kwargs)",
            "def f(x, y, /): return x + y",
            'def f(text="""a\nb\n""", count=2): return text * count',
            "def f(a, b): return [x for x in a if x in b]  # только общие",
        ]

        for source in examples:
            with self.subTest(source=source):
                result = format_source(source)

                self.assertIn(
                    "def f(\n        ",
                    result,
                )

                self.assertEqual(
                    ast.dump(ast.parse(result)),
                    ast.dump(ast.parse(source)),
                )

                self.assertEqual(
                    format_source(result),
                    result,
                )

        self.assertIn(
            "# только общие",
            format_source(examples[-1]),
        )

    def test_notebook_keeps_results(self):

        cell = {
            "cell_type": "code",
            "source": ["pick(1, 2)"],
            "outputs": [{"text": ["OK"]}],
            "execution_count": 7,
        }

        notebook = {
            "cells": [cell],
            "metadata": {"title": "Срез"},
        }

        formatted = format_file(
            Path("test.ipynb"),
            json.dumps(notebook),
        )

        actual = json.loads(formatted)

        self.assertIn(
            "pick(\n",
            actual["cells"][0]["source"],
        )

        actual["cells"][0]["source"] = cell["source"]

        self.assertEqual(
            actual,
            notebook,
        )

    def test_check_only_reports_changes(self):

        with TemporaryDirectory() as folder, patch("builtins.print"):
            path = Path(folder) / "sample.py"
            source = "pick(user, movie)\n"
            path.write_text(source)

            args = ["format_code", str(path)]

            with patch.object(
                sys,
                "argv",
                [*args, "--check"],
            ):
                self.assertEqual(
                    main(),
                    1,
                )

                self.assertEqual(
                    path.read_text(),
                    source,
                )

            with patch.object(
                sys,
                "argv",
                args,
            ):
                self.assertEqual(
                    main(),
                    0,
                )

                self.assertEqual(
                    path.read_text(),
                    format_source(source),
                )

            with patch.object(
                sys,
                "argv",
                [*args, "--check"],
            ):
                self.assertEqual(
                    main(),
                    0,
                )

    def test_keeps_metric_groups_and_unchanged_notebook(self):

        source = 'metrics = {\n    "hits": 1,\n\n    "time": 2,\n}\n'

        self.assertEqual(
            format_source(source),
            source,
        )

        notebook = json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["%time pick(1, 2)"],
                    },
                    {
                        "cell_type": "code",
                        "source": ["x = 1"],
                    },
                ],
            }
        )

        self.assertEqual(
            format_file(
                Path("test.ipynb"),
                notebook,
            ),
            notebook,
        )

    def test_long_condition_keeps_calls_together(self):

        first = 'set(member["liked"]) & set(member["excluded"])'
        second = 'set(member["genres"]) & set(member["blocked_genres"])'

        source = (
            f"if {first} or set(\n"
            '    member["genres"]\n'
            ') & set(member["blocked_genres"]):\n'
            "    raise ValueError\n"
        )

        expected = (
            f"if (\n    {first} or\n    {second}\n):\n    raise ValueError\n"
        )

        self.assertEqual(
            format_source(source),
            expected,
        )

        self.assertEqual(
            format_source(expected),
            expected,
        )

    def test_elif_preserves_grouping_and_comments(self):

        source = (
            "if liked or excluded:\n"
            "    pass\n"
            "elif (has_genres or has_movies) and "
            "is_profile_available_for_recommendations(member):\n"
            "    pass\n"
        )

        result = format_source(source)

        self.assertIn(
            "elif (\n"
            "    (has_genres or has_movies) and\n"
            "    is_profile_available_for_recommendations(member)\n"
            "):",
            result,
        )

        self.assertTrue(result.startswith("if liked or excluded:"))

        self.assertEqual(
            format_source(result),
            result,
        )

        commented = (
            "if (\n    first  # пояснение\n    or second\n):\n    pass\n"
        )

        self.assertEqual(
            format_source(commented),
            commented,
        )

    def test_separates_multiline_calculation_inside_loop(self):

        source = (
            "for movie_id, stats in movies.items():\n"
            "    movie = known.get(movie_id)\n"
            '    group = "known" if movie else "new"\n'
            '    counts[group] += stats["count"]\n'
            "    error = calc_error(stats, mean)\n"
            "    totals[group] += error\n"
        )

        expected = source.replace(
            "    error = calc_error(stats, mean)\n",
            "\n    error = calc_error(\n        stats,\n        mean,\n    )\n\n",
        )

        self.assertEqual(
            format_source(source),
            expected,
        )

        self.assertEqual(
            format_source(expected),
            expected,
        )

    def test_keeps_manual_groups_of_short_statements(self):

        source = (
            "user = profile.user\n"
            "likes = profile.likes\n"
            "seen = profile.seen\n"
            "\n"
            "scores = rank(likes)\n"
            "scores.drop(seen)\n"
        )

        self.assertEqual(
            format_source(source),
            source,
        )

    def test_keeps_comments_with_their_calculations(self):

        source = (
            "group = groups[key]\n"
            "# Считаем ошибку.\n"
            "error = calc_error(stats, mean)\n"
            "# Обновляем итог.\n"
            "totals[group] += error\n"
        )

        expected = (
            "group = groups[key]\n\n"
            "# Считаем ошибку.\n"
            "error = calc_error(\n"
            "    stats,\n"
            "    mean,\n"
            ")\n\n"
            "# Обновляем итог.\n"
            "totals[group] += error\n"
        )

        self.assertEqual(
            format_source(source),
            expected,
        )

        self.assertEqual(
            format_source(expected),
            expected,
        )
