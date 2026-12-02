WITH ratings AS (
    SELECT
        TRY_CAST(userId AS BIGINT) AS user_id,
        TRY_CAST(movieId AS BIGINT) AS movie_id,
        TRY_CAST(rating AS DOUBLE) AS rating,
        TRY_CAST(timestamp AS BIGINT) AS unix_seconds
    FROM read_csv(?, header = true, nullstr = '')
),
history AS (
    SELECT *
    FROM ratings
    WHERE user_id IS NOT NULL
      AND movie_id IS NOT NULL
      AND rating IS NOT NULL
      AND unix_seconds < ?
),
features AS (
    SELECT
        'user' AS entity_type,
        user_id AS entity_id,
        COUNT(*) AS rating_count,
        AVG(rating) AS mean_rating
    FROM history
    GROUP BY user_id

    UNION ALL

    SELECT
        'movie' AS entity_type,
        movie_id AS entity_id,
        COUNT(*) AS rating_count,
        AVG(rating) AS mean_rating
    FROM history
    GROUP BY movie_id
)
SELECT
    entity_type,
    entity_id,
    rating_count,
    mean_rating
FROM features
ORDER BY entity_type, entity_id;
