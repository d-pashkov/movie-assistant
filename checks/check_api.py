import importlib.util
import json
import unittest
from unittest.mock import patch


API_AVAILABLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("fastapi", "httpx2")
)


@unittest.skipUnless(
    API_AVAILABLE,
    "для тестов установите дополнение api",
)
class ApiChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):

        from fastapi.testclient import TestClient

        with patch.dict(
            "os.environ",
            {"MOVIE_ASSISTANT_DATA": ""},
        ):
            import api

        cls.api = api
        cls.client = TestClient(api.app)
        cls.addClassCleanup(cls.client.close)

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json(),
            {"status": "ok"},
        )

    def test_search_matches_cli_search(self):

        from app import search

        response = self.client.get(
            "/movies/search",
            params={"q": "  ДжУмАнДжИ  "},
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json(),
            search(
                self.api.library,
                "  ДжУмАнДжИ  ",
            ),
        )

    def test_search_rejects_empty_and_extra_query_parameters(self):

        for url in ("/movies/search?q=%20%20", "/movies/search?q=toy&other=x"):
            with self.subTest(url=url):
                self.assertEqual(
                    self.client.get(url).status_code,
                    422,
                )

    def test_recommendations_match_library(self):

        body = {
            "members": [{"liked": [8844]}, {"liked": [603]}],
            "rule": "maximin",
        }

        expected = self.api.library.recommend(
            members=[
                {
                    "liked": [8844],
                    "excluded": [],
                    "genres": [],
                    "blocked_genres": [],
                    "min_year": None,
                    "max_year": None,
                },
                {
                    "liked": [603],
                    "excluded": [],
                    "genres": [],
                    "blocked_genres": [],
                    "min_year": None,
                    "max_year": None,
                },
            ],
            rule="maximin",
        )

        response = self.client.post(
            "/recommendations",
            json=body,
        )

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json(),
            json.loads(
                json.dumps(
                    expected,
                    allow_nan=False,
                )
            ),
        )

    def test_recommendations_validate_strictly(self):

        invalid_bodies = (
            {"members": []},
            {"members": [{"liked": [True]}]},
            {
                "members": [
                    {
                        "liked": [8844],
                        "unknown": 1,
                    }
                ]
            },
            {"members": [{"min_year": 2020.0}]},
            {
                "members": [
                    {
                        "min_year": 2025,
                        "max_year": 2000,
                    }
                ]
            },
            {
                "members": [{}],
                "unexpected": 1,
            },
            {
                "members": [{}],
                "rule": "median",
            },
        )

        for body in invalid_bodies:
            with self.subTest(body=body):
                self.assertEqual(
                    self.client.post(
                        "/recommendations",
                        json=body,
                    ).status_code,
                    422,
                )

    def test_recommendations_reject_unknown_catalog_values(self):

        response = self.client.post(
            "/recommendations",
            json={"members": [{"liked": [999999999]}]},
        )

        self.assertEqual(
            response.status_code,
            422,
        )


if __name__ == "__main__":
    unittest.main()
