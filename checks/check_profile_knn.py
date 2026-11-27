import json
from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from scripts import profile_knn
from scripts.demo import KNN_SAMPLE


class ProfileTests(TestCase):
    def test_timings_and_reproducible_ranking(self):

        result = profile_knn.profile_knn(
            str(KNN_SAMPLE),
            9,
        )

        with (
            patch(
                "sys.argv",
                [
                    "profile_knn",
                    "--users",
                    "9",
                    "--ratings",
                    str(KNN_SAMPLE),
                ],
            ),
            redirect_stdout(StringIO()) as output,
        ):
            profile_knn.main()

        actual = json.loads(output.getvalue())

        self.assertEqual(
            actual["rankings_sha256"],
            result["rankings_sha256"],
        )

        self.assertGreater(
            actual["distinct_sources"],
            0,
        )

        stages = ["index", "neighbors", "ranking", "evaluation"]

        self.assertAlmostEqual(
            sum(
                actual[key + "_seconds"]
                for key in stages
            ),
            actual["total_seconds"],
        )

        self.assertTrue(all(
            actual[key + "_seconds"] >= 0
            for key in stages
        ))

        with patch(
            "sys.platform",
            "win32",
        ):
            self.assertIsNone(profile_knn.peak_rss_bytes())

        with self.assertRaises(ValueError):
            profile_knn.profile_knn(
                "missing.csv",
                0,
            )
