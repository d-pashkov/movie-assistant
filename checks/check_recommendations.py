from unittest import TestCase

from movie_assistant.models.recommendations import (
    generate_top_K_recommendations,
    sort_movies_by_ratings_count,
)


class RecommendationTests(TestCase):
    def test_order_and_short_list(self):

        order = sort_movies_by_ratings_count(
            {
                20: 1,
                10: 1,
                30: 2,
            }
        )

        self.assertEqual(
            order,
            [30, 10, 20],
        )

        self.assertEqual(
            generate_top_K_recommendations(
                order,
                {10, 30},
                2,
            ),
            [20],
        )

        self.assertEqual(
            generate_top_K_recommendations(
                order,
                set(),
                2,
            ),
            [30, 10],
        )
