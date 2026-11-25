from contextlib import redirect_stdout
from hashlib import sha256
from io import (
    BytesIO,
    StringIO,
)
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from movie_assistant.evaluation.experiments import (
    run_rating_experiment,
    run_recommendation_experiment,
)
from scripts import download_data as loader
from scripts.demo import (
    SAMPLE,
    show_knn_example,
)


class SetupTests(TestCase):
    def setUp(self):

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.archive = self.root / "sample.zip"

        self.files = {
            "movies.csv": b"movies",
            "ratings.csv": b"ratings",
            "links.csv": b"links",
        }

        with ZipFile(
            self.archive,
            "w",
        ) as stream:
            for name, content in self.files.items():
                stream.writestr(
                    "ml-32m/" + name,
                    content,
                )

            stream.writestr(
                "../unwanted",
                b"ignored",
            )

        self.start_patch = patch.multiple(
            loader,
            CSV_SHA256={
                k: sha256(v).hexdigest()
                for k, v in self.files.items()
            },
            ARCHIVE_SHA256=sha256(self.archive.read_bytes()).hexdigest(),
        )

        self.start_patch.start()
        self.addCleanup(self.start_patch.stop)

    def test_download_and_repeat(self):

        with patch.object(
            loader,
            "urlopen",
            return_value=BytesIO(self.archive.read_bytes()),
        ) as get:
            loader.prepare_data(self.data)
            loader.prepare_data(self.data)

            get.assert_called_once_with(
                loader.URL,
                timeout=60,
            )

        self.assertEqual(
            {
                p.name: p.read_bytes()
                for p in self.data.iterdir()
            },
            self.files,
        )

        self.assertFalse((self.root / "unwanted").exists())

    def test_cli_reports_conflict_without_overwriting_directory(self):

        self.data.mkdir()
        (self.data / "movies.csv").mkdir()

        with (
            patch.object(
                loader,
                "DATA_DIR",
                self.data,
            ),
            patch(
                "sys.argv",
                [
                    "download_data.py",
                    "--archive",
                    str(self.archive),
                ],
            ),
            patch(
                "sys.stderr",
                new_callable=StringIO,
            ) as error,
            self.assertRaises(SystemExit) as exit,
        ):
            loader.main()

        self.assertEqual(
            exit.exception.code,
            1,
        )

        self.assertIn(
            "Путь занят",
            error.getvalue(),
        )

        self.assertTrue((self.data / "movies.csv").is_dir())

    def test_cli_prepares_local_archive(self):

        with (
            patch.object(
                loader,
                "DATA_DIR",
                self.data,
            ),
            patch(
                "sys.argv",
                [
                    "download_data.py",
                    "--archive",
                    str(self.archive),
                ],
            ),
            redirect_stdout(StringIO()) as output,
        ):
            loader.main()

        self.assertIn(
            "links.csv",
            output.getvalue(),
        )

        self.assertEqual(
            (self.data / "links.csv").read_bytes(),
            self.files["links.csv"],
        )

    def test_add_links_to_existing_dataset(self):

        self.data.mkdir()

        for name in ("movies.csv", "ratings.csv"):
            (self.data / name).write_bytes(self.files[name])

        loader.prepare_data(
            self.data,
            self.archive,
        )

        self.assertEqual(
            (self.data / "links.csv").read_bytes(),
            self.files["links.csv"],
        )

    def test_keep_existing_file(self):

        self.data.mkdir()
        existing = self.data / "movies.csv"
        existing.write_bytes(self.files["movies.csv"])

        inode = existing.stat().st_ino

        loader.prepare_data(
            self.data,
            self.archive,
        )

        self.assertEqual(
            existing.stat().st_ino,
            inode,
        )

        self.assertEqual(
            (self.data / "ratings.csv").read_bytes(),
            b"ratings",
        )

    def test_unknown_local_data(self):

        self.data.mkdir()
        existing = self.data / "ratings.csv"
        existing.write_bytes(b"my data")

        with (
            patch.object(
                loader,
                "urlopen",
            ) as get,
            self.assertRaises(ValueError),
        ):
            loader.prepare_data(self.data)

        get.assert_not_called()

        self.assertEqual(
            existing.read_bytes(),
            b"my data",
        )

        self.assertFalse((self.data / "movies.csv").exists())

    def test_bad_archive(self):

        self.archive.write_bytes(b"broken")

        with self.assertRaises(ValueError):
            loader.prepare_data(
                self.data,
                self.archive,
            )

        self.assertEqual(
            list(self.data.iterdir()),
            [],
        )

    def test_bad_second_csv(self):

        with (
            patch.dict(
                loader.CSV_SHA256,
                {"ratings.csv": "wrong"},
            ),
            self.assertRaises(ValueError),
        ):
            loader.prepare_data(
                self.data,
                self.archive,
            )

        self.assertEqual(
            list(self.data.iterdir()),
            [],
        )

    def test_personal_demo(self):

        output = StringIO()

        with redirect_stdout(output):
            show_knn_example()

        text = output.getvalue()

        self.assertIn(
            "Популярность [50, 70, 40, 60], kNN [40, 50, 60, 70]",
            text,
        )

        self.assertIn(
            "Лидер 40 получил 1.115355",
            text,
        )

        self.assertIn(
            "Добор: [70]",
            text,
        )

        self.assertIn(
            "Добор: [20, 10, 30, 50]",
            text,
        )

        self.assertIn(
            "Нет доступных целей",
            text,
        )

    def test_demo_results(self):

        report = run_rating_experiment(str(SAMPLE))

        self.assertEqual(
            report["selection"]["best_m"],
            100,
        )

        # после валидации высоких оценок 6 из 8, а у фильма 40 оценок ещё нет
        expected = (
            (1 - 78 / 103) ** 2 + (76 / 102) ** 2 + (1 - 0.75) ** 2
        ) / 3

        brier = report["brier"][0]["smoothed_brier"]

        if brier is None:
            self.fail("Для трёх тестовых оценок Brier должен быть определён")

        self.assertAlmostEqual(
            brier,
            expected,
        )

        ranking = run_recommendation_experiment(
            str(SAMPLE),
            user_ids={1, 2, 3},
            K=2,
        )

        self.assertEqual(
            ranking["users"][1]["recommendations"],
            [30, 20],
        )

        self.assertEqual(
            ranking["mean_recall"],
            1.0,
        )

        ndcg = ranking["mean_ndcg"]

        if ndcg is None:
            self.fail("У пользователей демо есть релевантные фильмы")

        self.assertAlmostEqual(
            ndcg,
            (2 + 1 / log2(3)) / 3,
        )
