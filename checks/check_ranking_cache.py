"""сверка индексов, истории и рекомендаций до и после загрузки из кеша"""

import os
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from movie_assistant.datasets.ranking import (
    _top_neighbors,
    build_window,
    knn_scores,
    load_ratings,
    personal_candidates,
)
from movie_assistant.datasets.ranking_cache import (
    cache_path,
    load_year,
)
from scripts import recommend_ranker
from scripts.profile_ranking import (
    benchmark,
    profile_year,
)


class NeighborTests(TestCase):
    def test_partition_matches_full_sort_on_ties(self) -> None:

        rng = np.random.default_rng(42)

        for size in (0, 1, 4, 5, 6, 250, 10_000):
            ids = rng.permutation(size)

            for values in (
                rng.integers(
                    0,
                    4,
                    size=size,
                )
                / 4,
                np.ones(size),
                rng.random(size),
            ):
                expected = sorted(
                    zip(
                        ids.tolist(),
                        values.tolist(),
                    ),
                    key=lambda pair: (-pair[1], pair[0]),
                )

                for k in (1, 5, 10, size + 1):
                    self.assertEqual(
                        _top_neighbors(
                            ids,
                            values,
                            k,
                        ),
                        expected[:k],
                    )

    def test_block_before_top_k_and_sum(self) -> None:

        audience = csr_matrix(np.ones((9, 1)))
        viewers = audience.T.tocsr()

        # при равных баллах исключаем оба исходных фильма и два наименьших ID
        self.assertEqual(
            knn_scores(
                audience,
                viewers,
                sources=[3, 5],
                blocked={0, 1, 3, 5},
                k=3,
            ),
            {
                2: 2.0,
                4: 2.0,
                6: 2.0,
            },
        )

        self.assertEqual(
            knn_scores(
                audience,
                viewers,
                sources=[3],
                blocked=set(range(9)),
            ),
            {},
        )

        self.assertEqual(
            knn_scores(
                audience,
                viewers,
                sources=[],
                blocked=set(),
            ),
            {},
        )

        with self.assertRaises(ValueError):
            knn_scores(
                audience,
                viewers,
                sources=[3],
                blocked=set(),
                k=0,
            )


class CacheTests(TestCase):
    def setUp(self) -> None:

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.folder = Path(temp.name)
        self.ratings = self.folder / "ratings.csv"
        self.movies = self.folder / "movies.csv"

        self.movies.write_text(
            "movieId,title,genres\n"
            + "".join(
                f"{mid},Film {mid} (1999),Drama|Action\n"
                for mid in range(1, 15)
            )
        )

        self.ratings.write_text(
            "userId,movieId,rating,timestamp\n"
            "11,1,4,1577836799\n11,2,2,1577836798\n"
            "12,1,4,1577836750\n12,4,5,1577836751\n"
            "13,2,1,1577836777\n14,6,5,1200000000\n"
            "11,5,5,1577836800\n15,1,5,1577836801\n"
        )

    def test_shared_snapshot_matches_live_for_different_profiles(self) -> None:

        before, hit = load_year(
            self.folder,
            2020,
        )

        self.assertFalse(hit)

        with (
            patch(
                "movie_assistant.datasets.ranking_cache.load_ratings",
                side_effect=AssertionError,
            ),
            patch(
                "movie_assistant.datasets.ranking.fit_als",
                side_effect=AssertionError,
            ),
        ):
            cached, hit = load_year(
                self.folder,
                2020,
            )

        self.assertTrue(hit)

        self.assertEqual(
            cached.users.index.tolist(),
            [11, 12, 13],
        )

        self.assertEqual(
            len(cached.events),
            5,
        )

        for name in ("audience", "viewers", "content"):
            np.testing.assert_array_equal(
                getattr(cached, name).toarray(),
                getattr(before, name).toarray(),
            )

        np.testing.assert_array_equal(
            cached.user_factors,
            before.user_factors,
        )

        np.testing.assert_array_equal(
            cached.item_factors,
            before.item_factors,
        )

        with duckdb.connect() as db:
            load_ratings(
                db,
                self.ratings,
            )

            for uid, blocked in (
                (11, {3}),
                (12, {2, 8}),
                (13, set()),
                (11, set(range(1, 15))),
            ):
                live = build_window(
                    db,
                    self.folder,
                    year=2020,
                    sample=1,
                    user_id=uid,
                    excluded=blocked,
                )

                frame = personal_candidates(
                    cached,
                    uid,
                    blocked,
                )

                pd.testing.assert_frame_equal(
                    live.candidates,
                    frame,
                    check_exact=True,
                )

                self.assertFalse(set(frame.mid) & blocked)

        with self.assertRaises(ValueError):
            personal_candidates(
                cached,
                15,
                set(),
            )

    def test_checksum_invalidates_even_with_identical_size_and_mtime(
            self
    ) -> None:

        load_year(
            self.folder,
            2020,
        )

        stamp = self.ratings.stat()

        self.ratings.write_text(
            self.ratings.read_text().replace(
                "11,1,4",
                "11,1,1",
            )
        )

        os.utime(
            self.ratings,
            ns=(stamp.st_atime_ns, stamp.st_mtime_ns),
        )

        changed, hit = load_year(
            self.folder,
            2020,
        )

        self.assertFalse(hit)

        self.assertEqual(
            changed.users.loc[11, "avg_rating"],
            1.5,
        )

        self.movies.write_text(
            self.movies.read_text().replace(
                "Drama",
                "Comedy",
            )
        )

        self.assertFalse(
            load_year(
                self.folder,
                2020,
            )[1]
        )

        self.assertNotEqual(
            cache_path(
                self.folder,
                2020,
            ),
            cache_path(
                self.folder,
                2021,
            ),
        )

        with patch(
            "movie_assistant.datasets.ranking_cache.CACHE_VERSION",
            23,
        ):
            self.assertFalse(
                load_year(
                    self.folder,
                    2020,
                )[1]
            )

    def test_rebuild_on_corruption_and_atomic_write(self) -> None:

        path = cache_path(
            self.folder,
            2020,
        )

        load_year(
            self.folder,
            2020,
        )

        path.write_bytes(path.read_bytes()[:50])

        self.assertFalse(
            load_year(
                self.folder,
                2020,
            )[1]
        )

        old = path.read_bytes()

        with (
            patch(
                "movie_assistant.datasets.ranking_cache.CACHE_VERSION",
                24,
            ),
            patch(
                "movie_assistant.datasets.ranking_cache.np.savez",
                side_effect=OSError("disk full"),
            ),
            self.assertRaises(OSError),
        ):
            load_year(
                self.folder,
                2020,
            )

        self.assertEqual(
            path.read_bytes(),
            old,
        )

        self.assertEqual(
            list(path.parent.iterdir()),
            [path],
        )

        self.assertTrue(
            load_year(
                self.folder,
                2020,
            )[1]
        )

    def test_changed_during_preparation_is_not_published(self) -> None:

        with patch(
            "movie_assistant.datasets.ranking_cache._fingerprint",
            side_effect=["before", "after"],
        ):
            with self.assertRaisesRegex(
                ValueError,
                "изменились",
            ):
                load_year(
                    self.folder,
                    2020,
                )

        self.assertFalse(
            cache_path(
                self.folder,
                2020,
            ).exists()
        )

    def test_prepare_cli_and_profile_without_training_ranker(self) -> None:

        root = self.folder
        data = root / "data"
        data.mkdir()

        self.ratings.rename(data / "ratings.csv")
        self.movies.rename(data / "movies.csv")

        stream = StringIO()

        with (
            patch.object(
                recommend_ranker,
                "ROOT",
                root,
            ),
            patch(
                "sys.argv",
                ["recommend_ranker", "--year", "2020", "--prepare"],
            ),
            redirect_stdout(stream),
        ):
            recommend_ranker.main()

        prepared = json.loads(stream.getvalue())

        self.assertFalse(prepared["cache_hit"])

        self.assertGreater(
            prepared["cache_bytes"],
            0,
        )

        report = profile_year(
            data,
            2020,
            profiles=3,
        )

        self.assertTrue(report["cache_hit"])

        self.assertEqual(
            report["profiles"],
            3,
        )

        self.assertEqual(
            len(report["generation_s"]),
            3,
        )

        self.assertIn(
            "candidate_frame",
            report["cumulative_s"],
        )

        self.assertEqual(
            report["candidate_rows"],
            37,
        )

        self.assertEqual(
            set(benchmark(15)),
            {"list_slice_us", "islice_us", "full_sort_us", "partial_us"},
        )

        with self.assertRaises(ValueError):
            profile_year(
                data,
                2020,
                0,
            )

        with self.assertRaises(ValueError):
            benchmark(0)
