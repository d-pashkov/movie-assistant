from unittest import TestCase

from movie_assistant.datasets.catalog_matching import build_movie_id_index
from movie_assistant.schemas import (
    MovieIdIndex,
    MovieLink,
    MovieLensId,
    TmdbId,
)


class CheckMovieIdIndex(TestCase):
    def test_empty_links(self):

        index = build_movie_id_index(iter([]))

        self.assertIsInstance(
            index,
            MovieIdIndex,
        )

        self.assertEqual(
            index.movie_id_by_tmdb_id,
            {},
        )

        self.assertEqual(
            index.conflicting_tmdb_ids,
            set(),
        )

    def test_direction_and_missing_id(self):

        links = iter(
            [
                MovieLink(
                    MovieLensId(1),
                    TmdbId(862),
                ),
                MovieLink(
                    MovieLensId(721),
                    None,
                ),
                MovieLink(
                    MovieLensId(862),
                    TmdbId(88224),
                ),
            ]
        )

        self.assertEqual(
            build_movie_id_index(links),
            MovieIdIndex(
                {
                    TmdbId(862): MovieLensId(1),
                    TmdbId(88224): MovieLensId(862),
                },
                set(),
            ),
        )

    def test_repeated_link(self):

        link = MovieLink(
            MovieLensId(864),
            TmdbId(132641),
        )

        self.assertEqual(
            build_movie_id_index([link, link]),
            MovieIdIndex(
                {TmdbId(132641): MovieLensId(864)},
                set(),
            ),
        )

    def test_conflict_in_either_order(self):

        links = [
            MovieLink(
                MovieLensId(864),
                TmdbId(132641),
            ),
            MovieLink(
                MovieLensId(134006),
                TmdbId(132641),
            ),
        ]

        for pairs in (links, reversed(links)):
            self.assertEqual(
                build_movie_id_index(pairs),
                MovieIdIndex(
                    {},
                    {TmdbId(132641)},
                ),
            )

    def test_conflict_cannot_be_undone(self):

        links = [
            MovieLink(
                MovieLensId(864),
                TmdbId(132641),
            ),
            MovieLink(
                MovieLensId(134006),
                TmdbId(132641),
            ),
            MovieLink(
                MovieLensId(1),
                TmdbId(862),
            ),
            MovieLink(
                MovieLensId(864),
                TmdbId(132641),
            ),
            MovieLink(
                MovieLensId(99),
                TmdbId(132641),
            ),
        ]

        self.assertEqual(
            build_movie_id_index(iter(links)),
            MovieIdIndex(
                {TmdbId(862): MovieLensId(1)},
                {TmdbId(132641)},
            ),
        )
