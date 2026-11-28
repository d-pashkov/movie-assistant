from __future__ import annotations

import json
import io
import tempfile
import unittest
from contextlib import (
    redirect_stderr,
    redirect_stdout,
)
from datetime import date
from email.message import Message
from pathlib import Path
from urllib.error import (
    HTTPError,
    URLError,
)
from unittest.mock import patch
from urllib.request import Request

from movie_assistant.integrations import tmdb_catalog
from movie_assistant.integrations.tmdb_catalog import (
    CatalogError,
    MovieCard,
    load_catalog,
    update_catalog,
)


def snapshot(
        day: str,
        movies: list[dict[str, object]]
) -> dict[str, object]:

    return {
        "schema_version": 1,
        "snapshot_date": day,
        "movies": movies,
    }


def movie(
        movie_id: int,
        release: str | None,
        *,
        title: str | None = None
) -> dict[str, object]:

    return {
        "id": movie_id,
        "title": title or f"Movie {movie_id}",
        "genres": ["Drama"],
        "overview": "A short overview.",
        "release_date": release,
    }


class LoadCatalogTests(unittest.TestCase):
    def write_snapshot(
            self,
            directory: Path,
            day: str,
            movies: list[dict[str, object]]
    ) -> None:

        (directory / f"catalog-{day}.json").write_text(
            json.dumps(
                snapshot(
                    day,
                    movies,
                )
            ),
            encoding="utf-8",
        )

    def test_selects_latest_snapshot_not_after_as_of_and_filters_unreleased(
            self
    ) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)

            self.write_snapshot(
                cache,
                "2026-12-01",
                [
                    movie(
                        1,
                        "2000-01-01",
                    )
                ],
            )

            self.write_snapshot(
                cache,
                "2026-12-03",
                [
                    movie(
                        1,
                        "2000-01-01",
                        title="Updated title",
                    ),
                    movie(
                        2,
                        "2026-12-04",
                    ),
                    movie(
                        3,
                        None,
                    ),
                    movie(
                        4,
                        "2026-12-03",
                    ),
                ],
            )

            self.write_snapshot(
                cache,
                "2026-12-05",
                [
                    movie(
                        9,
                        "1999-01-01",
                    )
                ],
            )

            result = load_catalog(
                cache,
                date(
                    2026,
                    12,
                    4,
                ),
            )

        self.assertEqual(
            set(result),
            {1, 2, 4},
        )

        self.assertEqual(
            result[1].title,
            "Updated title",
        )

        self.assertEqual(
            result[4].release_date,
            date(
                2026,
                12,
                3,
            ),
        )

        self.assertEqual(
            result[2].release_date,
            date(
                2026,
                12,
                4,
            ),
        )

        self.assertIsInstance(
            result[1],
            MovieCard,
        )

    def test_missing_eligible_snapshot_fails_explicitly(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                load_catalog(
                    Path(temp_dir),
                    date(
                        2026,
                        12,
                        1,
                    ),
                )

    def test_bad_release_date_is_rejected(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)

            self.write_snapshot(
                cache,
                "2026-12-01",
                [
                    movie(
                        1,
                        "not-a-date",
                    )
                ],
            )

            with self.assertRaisesRegex(
                CatalogError,
                "invalid release date",
            ):
                load_catalog(
                    cache,
                    date(
                        2026,
                        12,
                        1,
                    ),
                )

    def test_noncanonical_snapshot_release_date_is_rejected(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)

            self.write_snapshot(
                cache,
                "2026-12-01",
                [
                    movie(
                        1,
                        "20000101",
                    )
                ],
            )

            with self.assertRaisesRegex(
                CatalogError,
                "invalid release date",
            ):
                load_catalog(
                    cache,
                    date(
                        2026,
                        12,
                        1,
                    ),
                )

    def test_filename_and_snapshot_date_must_agree(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)

            (cache / "catalog-2026-12-01.json").write_text(
                json.dumps(
                    snapshot(
                        "2026-12-02",
                        [],
                    )
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                CatalogError,
                "filename does not match",
            ):
                load_catalog(
                    cache,
                    date(
                        2026,
                        12,
                        3,
                    ),
                )


class UpdateCatalogTests(unittest.TestCase):
    def test_downloads_genre_names_and_limited_pages_then_writes_snapshot(
            self
    ) -> None:

        responses = [
            {
                "genres": [
                    {
                        "id": 18,
                        "name": "Drama",
                    }
                ]
            },
            {
                "page": 1,
                "total_pages": 3,
                "results": [
                    {
                        "id": 10,
                        "title": "Ten",
                        "overview": "Overview",
                        "genre_ids": [18],
                        "release_date": "2001-02-03",
                    }
                ],
            },
            {
                "page": 2,
                "total_pages": 3,
                "results": [
                    {
                        "id": 11,
                        "title": "Eleven",
                        "overview": "",
                        "genre_ids": [],
                        "release_date": "",
                    }
                ],
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir) / "cache"

            with (
                patch.object(
                    tmdb_catalog,
                    "_request_json",
                    side_effect=responses,
                ) as request,
                patch.object(
                    tmdb_catalog,
                    "_today_utc",
                    return_value=date(
                        2026,
                        12,
                        10,
                    ),
                ),
            ):
                destination = update_catalog(
                    cache,
                    token="test-token",
                    max_pages=2,
                )

            self.assertEqual(
                request.call_count,
                3,
            )

            self.assertEqual(
                destination.name,
                "catalog-2026-12-10.json",
            )

            payload = json.loads(destination.read_text(encoding="utf-8"))

            self.assertEqual(
                payload["pages_fetched"],
                2,
            )

            self.assertEqual(
                payload["movies"][0]["genres"],
                ["Drama"],
            )

            self.assertIsNone(payload["movies"][1]["release_date"])

            self.assertEqual(
                load_catalog(
                    cache,
                    date(
                        2026,
                        12,
                        10,
                    ),
                )[10].genres,
                ["Drama"],
            )

            self.assertEqual(
                list(cache.glob("*.tmp")),
                [],
            )

    def test_does_not_replace_same_day_without_refresh(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)
            existing = cache / "catalog-2026-12-10.json"

            existing.write_text(
                "original",
                encoding="utf-8",
            )

            with (
                patch.object(
                    tmdb_catalog,
                    "_download_catalog",
                ) as download,
                patch.object(
                    tmdb_catalog,
                    "_today_utc",
                    return_value=date(
                        2026,
                        12,
                        10,
                    ),
                ),
            ):
                result = update_catalog(
                    cache,
                    token="token",
                )

            self.assertEqual(
                result.read_text(encoding="utf-8"),
                "original",
            )

            download.assert_not_called()

    def test_refresh_replaces_atomically_and_preserves_old_snapshot(
            self
    ) -> None:

        fresh_movies = [
            movie(
                20,
                "2000-01-01",
            )
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)
            old_path = cache / "catalog-2026-12-09.json"

            old_path.write_text(
                "old snapshot",
                encoding="utf-8",
            )

            with patch.object(
                tmdb_catalog,
                "_download_catalog",
                return_value=(fresh_movies, 1),
            ):
                with patch.object(
                    tmdb_catalog,
                    "_today_utc",
                    return_value=date(
                        2026,
                        12,
                        10,
                    ),
                ):
                    updated = update_catalog(
                        cache,
                        token="token",
                        refresh=True,
                    )

            self.assertEqual(
                updated.name,
                "catalog-2026-12-10.json",
            )

            self.assertEqual(
                old_path.read_text(encoding="utf-8"),
                "old snapshot",
            )

            self.assertEqual(
                set(
                    load_catalog(
                        cache,
                        date(
                            2026,
                            12,
                            10,
                        ),
                    )
                ),
                {20},
            )

            self.assertEqual(
                len(list(cache.iterdir())),
                2,
            )

    def test_token_is_required_but_not_in_error(self) -> None:

        with patch.dict(
            "os.environ",
            {},
            clear=True,
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "TMDB_TOKEN",
            ) as caught:
                update_catalog(token=None)

        self.assertNotIn(
            "secret",
            str(caught.exception),
        )

    def test_page_limit_validation_happens_before_network(self) -> None:

        with patch.object(
            tmdb_catalog,
            "_get_genres",
        ) as get_genres:
            with self.assertRaises(ValueError):
                tmdb_catalog._download_catalog(
                    "token",
                    501,
                )

        get_genres.assert_not_called()

    def test_invalid_page_payload_is_rejected(self) -> None:

        with (
            patch.object(
                tmdb_catalog,
                "_get_genres",
                return_value={18: "Drama"},
            ),
            patch.object(
                tmdb_catalog,
                "_request_json",
                return_value={
                    "page": 2,
                    "total_pages": 1,
                    "results": [],
                },
            ),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "invalid page number",
            ):
                tmdb_catalog._download_catalog(
                    "token",
                    1,
                )

    def test_request_json_sets_bearer_header_and_parses_payload(self) -> None:

        class FakeResponse:
            status = 200

            def __enter__(self) -> FakeResponse:

                return self

            def __exit__(
                    self,
                    *_: object
            ) -> None:

                return None

            def read(self) -> bytes:

                return b'{"ok": true}'

        def fake_urlopen(
                request: Request,
                timeout: int
        ) -> FakeResponse:

            self.assertEqual(
                timeout,
                tmdb_catalog.REQUEST_TIMEOUT_SECONDS,
            )

            self.assertEqual(
                request.unredirected_hdrs["Authorization"],
                "Bearer secret",
            )

            return FakeResponse()

        with patch.object(
            tmdb_catalog,
            "urlopen",
            side_effect=fake_urlopen,
        ):
            self.assertEqual(
                tmdb_catalog._request_json(
                    "https://example.test",
                    "secret",
                ),
                {"ok": True},
            )

    def test_request_json_rejects_bad_json_and_http_errors_without_exposing_token(
            self
    ) -> None:

        class FakeResponse:
            status = 200

            def __enter__(self) -> FakeResponse:

                return self

            def __exit__(
                    self,
                    *_: object
            ) -> None:

                return None

            def read(self) -> bytes:

                return b"not json"

        with patch.object(
            tmdb_catalog,
            "urlopen",
            return_value=FakeResponse(),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "invalid JSON",
            ) as caught:
                tmdb_catalog._request_json(
                    "https://example.test",
                    "secret",
                )

        self.assertNotIn(
            "secret",
            str(caught.exception),
        )

    def test_request_json_normalizes_http_and_network_failures(self) -> None:

        with patch.object(
            tmdb_catalog,
            "urlopen",
            side_effect=HTTPError(
                "https://example.test",
                401,
                "unauthorized",
                Message(),
                None,
            ),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "HTTP 401",
            ):
                tmdb_catalog._request_json(
                    "https://example.test",
                    "secret",
                )

        with patch.object(
            tmdb_catalog,
            "urlopen",
            side_effect=URLError("offline"),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "Could not reach TMDB: offline",
            ):
                tmdb_catalog._request_json(
                    "https://example.test",
                    "secret",
                )

    def test_non_object_api_json_is_rejected(self) -> None:

        class FakeResponse:
            status = 200

            def __enter__(self) -> FakeResponse:

                return self

            def __exit__(
                    self,
                    *_: object
            ) -> None:

                return None

            def read(self) -> bytes:

                return b"[]"

        with patch.object(
            tmdb_catalog,
            "urlopen",
            return_value=FakeResponse(),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "JSON object",
            ):
                tmdb_catalog._request_json(
                    "https://example.test",
                    "secret",
                )

    def test_unknown_genre_and_conflicting_duplicate_ids_are_fatal(
            self
    ) -> None:

        with (
            patch.object(
                tmdb_catalog,
                "_get_genres",
                return_value={18: "Drama"},
            ),
            patch.object(
                tmdb_catalog,
                "_request_json",
                return_value={
                    "page": 1,
                    "total_pages": 1,
                    "results": [
                        {
                            "id": 10,
                            "title": "Ten",
                            "overview": "",
                            "genre_ids": [99],
                            "release_date": "2001-01-01",
                        }
                    ],
                },
            ),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "unknown genre id",
            ):
                tmdb_catalog._download_catalog(
                    "token",
                    1,
                )

    def test_conflicting_movie_id_across_pages_is_fatal(self) -> None:

        response1 = {
            "page": 1,
            "total_pages": 2,
            "results": [
                {
                    "id": 10,
                    "title": "Ten",
                    "overview": "first",
                    "genre_ids": [18],
                    "release_date": "2001-01-01",
                }
            ],
        }

        response2 = {
            "page": 2,
            "total_pages": 2,
            "results": [
                {
                    "id": 10,
                    "title": "Ten",
                    "overview": "changed",
                    "genre_ids": [18],
                    "release_date": "2001-01-01",
                }
            ],
        }

        with (
            patch.object(
                tmdb_catalog,
                "_get_genres",
                return_value={18: "Drama"},
            ),
            patch.object(
                tmdb_catalog,
                "_request_json",
                side_effect=[response1, response2],
            ),
        ):
            with self.assertRaisesRegex(
                CatalogError,
                "conflicting duplicate",
            ):
                tmdb_catalog._download_catalog(
                    "token",
                    2,
                )

    def test_refresh_failure_leaves_previous_snapshot_untouched(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)
            destination = cache / "catalog-2026-12-10.json"

            destination.write_text(
                "previous complete snapshot",
                encoding="utf-8",
            )

            with (
                patch.object(
                    tmdb_catalog,
                    "_download_catalog",
                    return_value=(
                        [
                            movie(
                                1,
                                "2000-01-01",
                            )
                        ],
                        1,
                    ),
                ),
                patch.object(
                    tmdb_catalog.os,
                    "replace",
                    side_effect=OSError("disk error"),
                ),
                patch.object(
                    tmdb_catalog,
                    "_today_utc",
                    return_value=date(
                        2026,
                        12,
                        10,
                    ),
                ),
            ):
                with self.assertRaises(OSError):
                    update_catalog(
                        cache,
                        token="token",
                        refresh=True,
                    )

            self.assertEqual(
                destination.read_text(encoding="utf-8"),
                "previous complete snapshot",
            )

            self.assertEqual(
                list(cache.glob("*.tmp")),
                [],
            )

    def test_cli_inspect_is_offline_and_reports_invalid_cache(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)

            (cache / "catalog-2026-12-10.json").write_text(
                "{}",
                encoding="utf-8",
            )

            stdout = io.StringIO()
            stderr = io.StringIO()

            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = tmdb_catalog._main(
                    [
                        "inspect",
                        "--cache",
                        str(cache),
                        "--as-of",
                        "2026-12-10",
                    ]
                )

            self.assertEqual(
                status,
                2,
            )

            self.assertIn(
                "Unsupported or invalid",
                stderr.getvalue(),
            )

            self.assertEqual(
                stdout.getvalue(),
                "",
            )

    def test_cli_update_uses_default_page_limit(self) -> None:

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(
                    tmdb_catalog,
                    "update_catalog",
                    return_value=Path(temp_dir) / "snapshot.json",
                ) as update,
                redirect_stdout(io.StringIO()),
            ):
                status = tmdb_catalog._main(["update", "--cache", temp_dir])

        self.assertEqual(
            status,
            0,
        )

        update.assert_called_once_with(
            Path(temp_dir),
            max_pages=tmdb_catalog.DEFAULT_MAX_PAGES,
            refresh=False,
        )


class CatalogIntegrityTests(unittest.TestCase):
    def test_empty_refresh_does_not_destroy_cached_data(self):

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)

            existing = (
                cache / f"catalog-{tmdb_catalog._today_utc().isoformat()}.json"
            )

            existing.write_text("original")

            with patch.dict(
                "os.environ",
                {},
                clear=True,
            ):
                self.assertEqual(
                    update_catalog(cache),
                    existing,
                )

            with (
                patch.object(
                    tmdb_catalog,
                    "_get_genres",
                    return_value={},
                ),
                patch.object(
                    tmdb_catalog,
                    "_request_json",
                    return_value={
                        "page": 1,
                        "total_pages": 0,
                        "results": [],
                    },
                ),
                self.assertRaises(CatalogError),
            ):
                update_catalog(
                    cache,
                    token="test",
                    refresh=True,
                )

            self.assertEqual(
                existing.read_text(),
                "original",
            )

    def test_invalid_remote_fields(self):

        raw = dict(
            id=9,
            title="Example",
            overview="",
            genre_ids=[1],
            release_date="2010-01-01",
        )

        for field, value in [
            ("id", True),
            ("title", " "),
            ("overview", None),
            ("genre_ids", [True]),
            ("release_date", 1),
            ("release_date", "2020-02-31"),
            ("release_date", "20200101"),
        ]:
            with (
                self.subTest(
                    field=field,
                    value=value,
                ),
                self.assertRaises(CatalogError),
            ):
                tmdb_catalog._parse_movie(
                    raw={
                        **raw,
                        field: value,
                    },
                    genres_by_id={1: "Drama"},
                )

        with self.assertRaises(CatalogError):
            tmdb_catalog._parse_movie(
                raw=None,
                genres_by_id={},
            )

        pair = {
            "id": 1,
            "name": "Drama",
        }

        for genres in [
            None,
            [None],
            [{}],
            [pair, pair],
        ]:
            with (
                patch.object(
                    tmdb_catalog,
                    "_request_json",
                    return_value={"genres": genres},
                ),
                self.assertRaises(CatalogError),
            ):
                tmdb_catalog._get_genres("test")

    def test_corrupt_snapshot_fields(self):

        good = movie(
            1,
            "2000-01-01",
        )

        for payload in [
            None,
            {"schema_version": 1},
            snapshot(
                "invalid",
                [],
            ),
            snapshot(
                "2000-01-01",
                [good, good],
            ),
            snapshot(
                "2000-01-01",
                [
                    {
                        **good,
                        "title": "",
                    }
                ],
            ),
            snapshot(
                "2000-01-01",
                [
                    {
                        **good,
                        "release_date": 7,
                    }
                ],
            ),
        ]:
            with (
                self.subTest(payload=payload),
                self.assertRaises(CatalogError),
            ):
                tmdb_catalog._validate_snapshot(payload)

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)

            with self.assertRaises(FileNotFoundError):
                load_catalog(
                    cache / "missing",
                    date.today(),
                )

            file = cache / "catalog-2030-13-99.json"
            file.touch()

            with self.assertRaises(FileNotFoundError):
                load_catalog(
                    cache,
                    date.today(),
                )

            with self.assertRaises(CatalogError):
                load_catalog(
                    file,
                    date.today(),
                )


if __name__ == "__main__":
    unittest.main()
