WITH ratings AS (
    SELECT
        TRY_CAST(userId AS BIGINT) AS user_id,
        TRY_CAST(movieId AS BIGINT) AS movie_id,
        TRY_CAST(rating AS DOUBLE) AS rating,
        TRY_CAST(timestamp AS BIGINT) AS unix_seconds
    FROM read_csv(?, header = true, nullstr = '')
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY unix_seconds DESC, movie_id ASC, rating DESC
        ) AS position
    FROM ratings
    WHERE user_id IS NOT NULL
      AND movie_id IS NOT NULL
      AND rating IS NOT NULL
      AND unix_seconds IS NOT NULL
)
SELECT
    user_id,
    movie_id,
    rating,
    unix_seconds
FROM ranked
WHERE position = 1
ORDER BY user_id;
