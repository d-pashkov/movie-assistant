WITH ratings AS (
    SELECT
        TRY_CAST(movieId AS BIGINT) AS movie_id,
        TRY_CAST(rating AS DOUBLE) AS rating
    FROM read_csv(?, header = true, nullstr = '')
)
SELECT
    movie_id,
    COUNT(*) AS rating_count,
    AVG(rating) AS mean_rating
FROM ratings
WHERE movie_id IS NOT NULL
  AND rating IS NOT NULL
GROUP BY movie_id
ORDER BY rating_count DESC, mean_rating DESC, movie_id ASC;
