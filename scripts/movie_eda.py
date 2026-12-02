"""сводная статистика MovieLens без идентификаторов зрителей"""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/eda/summary.json"
TEST_START = 1_577_836_800
TEST_END = 1_735_689_600
TEST_USER_MIN = 5_001
TEST_USER_MAX = 10_000
RATING_THRESHOLD = 4.0
CONCENTRATION_SHARES = (0.001, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0)


def _rows(
        connection: duckdb.DuckDBPyConnection,
        query: str,
        *parameters: Any
) -> list[dict[str, Any]]:

    cursor = connection.execute(
        query,
        parameters,
    )

    names = [
        column[0]
        for column in cursor.description
    ]

    return [
        {
            name: float(value) if isinstance(value, Decimal) else value
            for name, value in zip(
                names,
                row,
            )
        }
        for row in cursor.fetchall()
    ]


def _database(
        ratings_path: Path,
        movies_path: Path
) -> duckdb.DuckDBPyConnection:

    connection = duckdb.connect()

    connection.execute("SET memory_limit='2GB'")
    connection.execute("SET threads=4")
    connection.execute("SET TimeZone='UTC'")

    connection.execute(
        """
            CREATE TABLE ratings AS
            SELECT
                userId::INTEGER AS user_id,
                movieId::INTEGER AS movie_id,
                rating::DOUBLE AS rating,
                timestamp::BIGINT AS stamp
            FROM read_csv(?, header=true)
        """,
        [str(ratings_path)],
    )

    connection.execute(
        """
            CREATE TABLE movies AS
            SELECT
                movieId::INTEGER AS movie_id,
                title,
                genres,
                TRY_CAST(
                    regexp_extract(title, '\\(([0-9]{4})\\)$', 1) AS INTEGER
                ) AS year
            FROM read_csv(?, header=true)
        """,
        [str(movies_path)],
    )

    return connection


def build_summary(
        ratings_path: Path,
        movies_path: Path
) -> dict[str, Any]:

    connection = _database(
        ratings_path,
        movies_path,
    )

    try:
        counts = _rows(
            connection,
            """
                WITH pairs AS (
                    SELECT user_id, movie_id
                    FROM ratings
                    GROUP BY user_id, movie_id
                ),
                totals AS (
                    SELECT
                        (SELECT count(*) FROM ratings) AS rating_events,
                        (SELECT count(DISTINCT user_id) FROM ratings) AS users,
                        (SELECT count(*) FROM movies) AS catalog_movies,
                        (SELECT count(DISTINCT movie_id) FROM ratings) AS rated_movies,
                        (SELECT count(*) FROM pairs) AS unique_user_movie_pairs
                )
                SELECT
                    *,
                    unique_user_movie_pairs::DOUBLE
                        / NULLIF(users * catalog_movies, 0) AS pair_density,
                    1.0 - unique_user_movie_pairs::DOUBLE
                        / NULLIF(users * catalog_movies, 0) AS catalog_sparsity
                FROM totals
            """,
        )[0]

        counts["denominators"] = {
            "pair_density": (
                "unique user–movie pairs / (users with at least one "
                "rating × all catalog movies)"
            ),
            "catalog_sparsity": (
                "1 − pair_density; catalog includes unrated movies"
            ),
        }

        rating_distribution = _rows(
            connection,
            """
                SELECT
                    rating,
                    count(*) AS events,
                    count(*)::DOUBLE
                        / (SELECT count(*) FROM ratings)
                        AS share_of_all_events
                FROM ratings
                GROUP BY rating
                ORDER BY rating
            """,
        )

        activity = _rows(
            connection,
            """
                WITH per_user AS (
                    SELECT user_id, count(*) AS events
                    FROM ratings
                    GROUP BY user_id
                ),
                bucketed AS (
                    SELECT
                        CASE
                            WHEN events = 1 THEN '1'
                            WHEN events <= 5 THEN '2–5'
                            WHEN events <= 10 THEN '6–10'
                            WHEN events <= 25 THEN '11–25'
                            WHEN events <= 50 THEN '26–50'
                            WHEN events <= 100 THEN '51–100'
                            WHEN events <= 500 THEN '101–500'
                            ELSE '501+'
                        END AS bucket,
                        CASE
                            WHEN events = 1 THEN 1
                            WHEN events <= 5 THEN 2
                            WHEN events <= 10 THEN 3
                            WHEN events <= 25 THEN 4
                            WHEN events <= 50 THEN 5
                            WHEN events <= 100 THEN 6
                            WHEN events <= 500 THEN 7
                            ELSE 8
                        END AS bucket_order
                    FROM per_user
                )
                SELECT
                    bucket,
                    count(*) AS users,
                    count(*)::DOUBLE
                        / (SELECT count(DISTINCT user_id) FROM ratings)
                        AS share_of_users
                FROM bucketed
                GROUP BY bucket, bucket_order
                ORDER BY bucket_order
            """,
        )

        liked = _rows(
            connection,
            f"""
                WITH per_user AS (
                    SELECT
                        user_id,
                        count(DISTINCT movie_id) FILTER (
                            WHERE rating >= {RATING_THRESHOLD}
                        ) AS liked_movies
                    FROM ratings
                    GROUP BY user_id
                ),
                bucketed AS (
                    SELECT
                        CASE
                            WHEN liked_movies = 0 THEN '0'
                            WHEN liked_movies <= 5 THEN '1–5'
                            ELSE '6+'
                        END AS bucket,
                        CASE
                            WHEN liked_movies = 0 THEN 1
                            WHEN liked_movies <= 5 THEN 2
                            ELSE 3
                        END AS bucket_order
                    FROM per_user
                )
                SELECT
                    bucket,
                    count(*) AS users,
                    count(*)::DOUBLE
                        / (SELECT count(DISTINCT user_id) FROM ratings)
                        AS share_of_users
                FROM bucketed
                GROUP BY bucket, bucket_order
                ORDER BY bucket_order
            """,
        )

        concentration = _rows(
            connection,
            """
                WITH popularity AS (
                    SELECT
                        m.movie_id,
                        count(r.movie_id) AS events
                    FROM movies m LEFT JOIN ratings r USING (movie_id)
                    GROUP BY m.movie_id
                ),
                ranked AS (
                    SELECT
                        events,
                        row_number() OVER (ORDER BY events DESC, movie_id) AS rank
                    FROM popularity
                ),
                thresholds AS (
                    SELECT unnest(
                        [0.001, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
                    ) AS catalog_share
                )
                SELECT
                    catalog_share,
                    greatest(
                        1,
                        ceil(catalog_share * (SELECT count(*) FROM movies))
                    )::BIGINT AS movies_in_top,
                    coalesce(
                        (
                            SELECT sum(events)
                            FROM ranked
                            WHERE rank <= greatest(
                                1,
                                ceil(catalog_share * (SELECT count(*) FROM movies))
                            )
                        ),
                        0
                    ) AS rating_events,
                    coalesce(
                        (
                            SELECT sum(events)
                            FROM ranked
                            WHERE rank <= greatest(
                                1,
                                ceil(catalog_share * (SELECT count(*) FROM movies))
                            )
                        ),
                        0
                    )::DOUBLE
                        / (SELECT count(*) FROM ratings)
                        AS share_of_all_rating_events
                FROM thresholds
                ORDER BY catalog_share
            """,
        )

        yearly_genres = _rows(
            connection,
            f"""
                WITH high AS (
                    SELECT
                        date_part('year', to_timestamp(r.stamp))::INTEGER AS year,
                        genre,
                        count(*) AS high_rating_events
                    FROM ratings r JOIN movies m USING (movie_id)
                    CROSS JOIN UNNEST(string_split(m.genres, '|')) AS g(genre)
                    WHERE r.stamp >= 820454400 AND r.stamp < 1672531200
                      AND r.rating >= {RATING_THRESHOLD}
                      AND m.genres <> '(no genres listed)' AND m.genres <> ''
                    GROUP BY 1, 2
                ),
                totals AS (
                    SELECT
                        date_part('year', to_timestamp(r.stamp))::INTEGER AS year,
                        count(*) AS all_high_rating_events
                    FROM ratings r JOIN movies m USING (movie_id)
                    WHERE r.stamp >= 820454400 AND r.stamp < 1672531200
                      AND r.rating >= {RATING_THRESHOLD}
                    GROUP BY 1
                )
                SELECT
                    h.year,
                    h.genre,
                    h.high_rating_events,
                    t.all_high_rating_events,
                    h.high_rating_events::DOUBLE
                        / t.all_high_rating_events
                        AS share_of_all_high_rating_events
                FROM high h JOIN totals t USING (year)
                WHERE h.year BETWEEN 1996 AND 2022
                ORDER BY h.year, h.genre
            """,
        )

        profile_stats = _rows(
            connection,
            f"""
                WITH before_cutoff AS (
                    SELECT *
                    FROM ratings
                    WHERE stamp < {TEST_START}
                ),
                pairs AS (
                    SELECT user_id, movie_id
                    FROM before_cutoff
                    GROUP BY user_id, movie_id
                )
                SELECT
                    (SELECT count(*) FROM before_cutoff) AS rating_events,
                    (SELECT count(DISTINCT user_id) FROM before_cutoff) AS users,
                    (SELECT count(DISTINCT movie_id) FROM before_cutoff) AS rated_movies,
                    (SELECT count(*) FROM pairs) AS unique_user_movie_pairs,
                    count(*) FILTER (
                        WHERE rating >= {RATING_THRESHOLD}
                    ) AS high_rating_events,
                    count(*) FILTER (
                        WHERE rating >= {RATING_THRESHOLD}
                    )::DOUBLE
                        / NULLIF((SELECT count(*) FROM before_cutoff), 0)
                        AS high_rating_event_share
                FROM before_cutoff
            """,
        )[0]

        profile_genres = _rows(
            connection,
            f"""
                WITH high AS (
                    SELECT
                        genre,
                        count(*) AS high_rating_events
                    FROM ratings r JOIN movies m USING (movie_id)
                    CROSS JOIN UNNEST(string_split(m.genres, '|')) AS g(genre)
                    WHERE r.stamp < {TEST_START} AND r.rating >= {RATING_THRESHOLD}
                      AND m.genres <> '(no genres listed)' AND m.genres <> ''
                    GROUP BY genre
                )
                SELECT
                    genre,
                    high_rating_events,
                    high_rating_events::DOUBLE / (
                        SELECT count(*)
                        FROM ratings
                        WHERE stamp < {TEST_START}
                          AND rating >= {RATING_THRESHOLD}
                    ) AS share_of_all_high_rating_events
                FROM high
                ORDER BY high_rating_events DESC, genre
                LIMIT 15
            """,
        )

        cold = _rows(
            connection,
            f"""
                WITH eligible_catalog AS (
                    SELECT
                        movie_id,
                        genres
                    FROM movies
                    WHERE year < 2020
                ),
                targets AS (
                    SELECT DISTINCT
                        r.user_id,
                        r.movie_id,
                        c.genres
                    FROM ratings r JOIN eligible_catalog c USING (movie_id)
                    WHERE r.user_id BETWEEN {TEST_USER_MIN} AND {TEST_USER_MAX}
                      AND r.stamp >= {TEST_START} AND r.stamp < {TEST_END}
                      AND r.rating >= {RATING_THRESHOLD}
                      AND NOT EXISTS (
                          SELECT 1 FROM ratings p
                          WHERE p.user_id = r.user_id
                            AND p.movie_id = r.movie_id
                            AND p.stamp < {TEST_START}
                      )
                      AND EXISTS (
                          SELECT 1 FROM ratings p
                          WHERE p.user_id = r.user_id
                            AND p.stamp < {TEST_START}
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM ratings p
                          WHERE p.movie_id = r.movie_id
                            AND p.stamp < {TEST_START}
                      )
                ),
                target_movies AS (
                    SELECT DISTINCT movie_id
                    FROM targets
                ),
                future_popularity AS (
                    SELECT
                        r.movie_id,
                        count(*) AS events
                    FROM ratings r JOIN target_movies t USING (movie_id)
                    WHERE r.stamp >= {TEST_START} AND r.stamp < {TEST_END}
                    GROUP BY r.movie_id
                )
                SELECT
                    count(*) AS target_user_movie_pairs,
                    count(DISTINCT user_id) AS distinct_users,
                    count(DISTINCT targets.movie_id) AS distinct_movies,
                    count(*) FILTER (
                        WHERE genres = '(no genres listed)' OR genres = ''
                    ) AS targets_without_genre,
                    count(*) FILTER (
                        WHERE genres <> '(no genres listed)' AND genres <> ''
                    ) AS targets_with_genre,
                    (SELECT median(events) FROM future_popularity)
                        AS median_future_ratings_per_target_movie
                FROM targets
            """,
        )[0]

        cold["comparison"] = {
            "expected_target_user_movie_pairs": 170,
            "expected_users_with_targets": 49,
            "matches_reference_counts": cold["target_user_movie_pairs"] == 170
            and cold["distinct_users"] == 49,
        }

        return {
            "dataset": "MovieLens 32M",
            "privacy": (
                "No user IDs or user-level records are included; user "
                "counts are aggregated."
            ),
            "definitions": {
                "positive_rating_threshold": RATING_THRESHOLD,
                "rating_event": (
                    "One raw CSV row; repeated user–movie ratings remain "
                    "separate events."
                ),
                "unique_user_movie_pair": (
                    "Distinct (userId, movieId) pair across all raw events."
                ),
                "catalog_sparsity": (
                    "One minus distinct user–movie pairs divided by users "
                    "× all catalog movies."
                ),
                "yearly_genre_share": (
                    "High-rating events for the genre divided by all "
                    "high-rating events in that calendar year; "
                    "multi-genre events count in each genre numerator."
                ),
                "liked_movie_share": (
                    "Users with the bucketed number of distinct movies "
                    "rated at least 4 divided by all users with any "
                    "rating."
                ),
            },
            "counts": counts,
            "rating_distribution": rating_distribution,
            "user_activity_distribution": {
                "unit": "raw rating events per user",
                "denominator_users": counts["users"],
                "buckets": activity,
            },
            "liked_movies_per_user": {
                "threshold": RATING_THRESHOLD,
                "unit": "distinct movies rated at least 4",
                "denominator_users": counts["users"],
                "buckets": liked,
            },
            "popularity_concentration": {
                "unit": (
                    "fraction of all raw rating events on the top share "
                    "of catalog movies, ranked by event count"
                ),
                "curve": concentration,
            },
            "yearly_genre_preferences": {
                "years": [1996, 2022],
                "unit": "high-rating events by movie genre and calendar year",
                "rows": yearly_genres,
            },
            "profile_before_2020": {
                "cutoff_unix_seconds_exclusive": TEST_START,
                **profile_stats,
                "top_genres_by_high_rating_events": profile_genres,
            },
            "cold_test_targets": {
                "period_unix_seconds": [TEST_START, TEST_END],
                "eligible_catalog": (
                    "Movie title release year is known and earlier than "
                    "2020; zero raw rating events before test start."
                ),
                "target_rule": (
                    "Users 5001–10000 with any pre-test rating, rating at "
                    "least 4 during test period, no prior rating by that "
                    "same user for the movie, and movie has no pre-test "
                    "ratings."
                ),
                "future_popularity": (
                    "Median raw rating-event count during the test period "
                    "across distinct target movies."
                ),
                **cold,
            },
        }
    finally:
        connection.close()


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--ratings",
        type=Path,
        default=ROOT / "data/ratings.csv",
    )

    parser.add_argument(
        "--movies",
        type=Path,
        default=ROOT / "data/movies.csv",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    summary = build_summary(
        args.ratings,
        args.movies,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
