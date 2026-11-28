from datetime import date
from unittest import TestCase

from movie_assistant.datasets.catalog_matching import (
    build_movie_id_index,
    select_available_movies,
)
from movie_assistant.schemas import (
    MovieIdIndex,
    MovieLink,
    MovieLensId,
    TmdbId,
)


class CheckAvailableMovies(TestCase):
    def setUp(self):

        self.day = date(
            2026,
            12,
            8,
        )

        self.before = date(
            2026,
            12,
            7,
        )

        self.after = date(
            2026,
            12,
            9,
        )

        self.index = MovieIdIndex(
            {
                TmdbId(862): MovieLensId(1),
                TmdbId(8844): MovieLensId(2),
            },
            {TmdbId(132641)},
        )

    def test_future_snapshot_even_if_empty(self):

        with self.assertRaises(ValueError):
            select_available_movies(
                {},
                self.index,
                snapshot_date=self.after,
                as_of=self.day,
            )

    def test_empty_snapshot(self):

        self.assertEqual(
            select_available_movies(
                {},
                self.index,
                snapshot_date=self.day,
                as_of=self.day,
            ),
            {},
        )

    def test_release_dates(self):

        dates: dict[int, date | None] = {
            862: self.before,
            8844: None,
            10: self.day,
            11: self.after,
        }

        self.assertEqual(
            select_available_movies(
                dates,
                self.index,
                snapshot_date=self.day,
                as_of=self.day,
            ),
            {
                862: 1,
                10: None,
            },
        )

    def test_missing_link_and_conflict(self):

        dates: dict[int, date | None] = {
            132641: self.day,
            2000001: self.day,
        }

        self.assertEqual(
            select_available_movies(
                dates,
                self.index,
                snapshot_date=self.before,
                as_of=self.day,
            ),
            {2000001: None},
        )

    def test_reuse_snapshot_without_mutation(self):

        dates: dict[int, date | None] = {
            862: self.day,
            8844: self.after,
            132641: self.before,
        }

        original_dates = dates.copy()

        today = select_available_movies(
            dates,
            self.index,
            snapshot_date=self.day,
            as_of=self.day,
        )

        tomorrow = select_available_movies(
            dates,
            self.index,
            snapshot_date=self.day,
            as_of=self.after,
        )

        self.assertEqual(
            today,
            {862: 1},
        )

        self.assertEqual(
            tomorrow,
            {
                862: 1,
                8844: 2,
            },
        )

        self.assertEqual(
            dates,
            original_dates,
        )

        self.assertEqual(
            self.index,
            MovieIdIndex(
                {
                    TmdbId(862): MovieLensId(1),
                    TmdbId(8844): MovieLensId(2),
                },
                {TmdbId(132641)},
            ),
        )

    def test_index_from_links(self):

        links = [
            MovieLink(
                MovieLensId(1),
                TmdbId(862),
            ),
            MovieLink(
                MovieLensId(864),
                TmdbId(132641),
            ),
            MovieLink(
                MovieLensId(134006),
                TmdbId(132641),
            ),
        ]

        index = build_movie_id_index(iter(links))

        dates: dict[int, date | None] = {
            862: self.day,
            132641: self.day,
            2000001: self.day,
        }

        self.assertEqual(
            select_available_movies(
                dates,
                index,
                snapshot_date=self.day,
                as_of=self.day,
            ),
            {
                862: 1,
                2000001: None,
            },
        )
