from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)


class MainImportTests(TestCase):
    def test_app_loads_examples_without_demos_or_experiments(self):

        project_root = Path(__file__).resolve().parents[1]

        script = """
import sys
sys.path.insert(0, sys.argv[1])
import app

sys.argv = ["app.py", "--search", "Джуманджи"]
app.main()
for name in sys.modules:
    if name.startswith(("scripts.", "movie_assistant.evaluation.")):
        raise AssertionError(name)
"""

        with TemporaryDirectory() as empty_dir:
            result = run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    script,
                    str(project_root),
                ],
                cwd=empty_dir,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

    def test_import_does_not_require_movie_data_files(self):

        project_root = Path(__file__).resolve().parents[1]

        import_main = (
            "import sys\nsys.path.insert(0, sys.argv[1])\nimport main"
        )

        with TemporaryDirectory() as empty_dir:
            result = run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    import_main,
                    str(project_root),
                ],
                cwd=empty_dir,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )


class RatingRunTests(TestCase):
    def test_run_uses_training_mean_for_both_rules(self):

        project_root = Path(__file__).resolve().parents[1]

        with TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            data.mkdir()

            (data / "movies.csv").write_text(
                "movieId,title,genres\n1,A,Drama\n2,B,Drama\n3,C,Comedy\n",
                encoding="utf-8",
            )

            (data / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "1,1,5.0,1577836797\n"
                "2,1,5.0,1577836798\n"
                "1,2,2.0,1577836799\n"
                "2,2,2.0,1577836800\n"
                "2,3,5.0,1577836801\n",
                encoding="utf-8",
            )

            result = run(
                [
                    sys.executable,
                    "-B",
                    str(project_root / "main.py"),
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        self.assertIn(
            "MSE общей средней: 2.5",
            result.stdout,
        )

        self.assertIn(
            "MSE по фильму: 0.5",
            result.stdout,
        )

        mse_values = [
            float(line.rsplit(maxsplit=1)[-1])
            for line in result.stdout.strip().splitlines()[-2:]
        ]

        self.assertEqual(
            mse_values,
            [2.5, 0.5],
        )


if __name__ == "__main__":
    main()
