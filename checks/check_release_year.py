from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import (
    TestCase,
    main,
)

from movie_assistant.datasets.catalog import extract_release_year
from movie_assistant.datasets.data import read_movies_base


class ReleaseYearTests(TestCase):
    def test_only_the_last_year_counts(self):

        self.assertEqual(
            extract_release_year("Solaris (1972) (2002)"),
            2002,
        )

    def test_titles(self):

        cases = [
            ("Toy Story (1995)", 1995),
            ("Twelve Monkeys (a.k.a. 12 Monkeys) (1995)", 1995),
            ("2001: A Space Odyssey (1968)", 1968),
            ("Deadly Advice(1994)", 1994),
            ("(0007)", 7),
            ("Terrible Joe Moran", None),
            ("The Naked Truth (1957) (Your Past Is Showing)", None),
            ("Film (1995) ", None),
            ("Film (999)", None),
            ("Film (12345)", None),
            ("Film (20O1)", None),
            ("Film (2001", None),
            ("", None),
            ("1234)", None),
            ("Film (１９９５)", None),
            ("Film (²001)", None),
        ]

        for title, expected in cases:
            with self.subTest(title=title):
                actual = extract_release_year(title)

                self.assertEqual(
                    actual,
                    expected,
                )

                if expected is not None:
                    self.assertIsInstance(
                        actual,
                        int,
                    )

    def test_loader(self):

        with TemporaryDirectory() as folder:
            path = Path(folder) / "movies.csv"

            path.write_text(
                "movieId,title,genres\n"
                "32,Twelve Monkeys (a.k.a. 12 Monkeys) (1995),Mystery|Sci-Fi\n"
                "123619,Terrible Joe Moran,(no genres listed)\n"
                '25936,"Babe Ruth Story, The (1948) ",Drama\n',
                encoding="utf-8",
            )

            catalog = read_movies_base(str(path))

        self.assertEqual(
            [
                movie["movie_id"]
                for movie in catalog
            ],
            [32, 123619, 25936],
        )

        self.assertEqual(
            [
                movie["title"]
                for movie in catalog
            ],
            [
                "Twelve Monkeys (a.k.a. 12 Monkeys) (1995)",
                "Terrible Joe Moran",
                "Babe Ruth Story, The (1948) ",
            ],
        )

        self.assertEqual(
            [
                movie["genres"]
                for movie in catalog
            ],
            [
                ["Mystery", "Sci-Fi"],
                [],
                ["Drama"],
            ],
        )

        self.assertEqual(
            [
                movie["year"]
                for movie in catalog
            ],
            [1995, None, None],
        )


if __name__ == "__main__":
    main()
