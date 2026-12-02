WITH ratings AS (
    SELECT
        TRY_CAST(userId AS BIGINT) AS user_id,
        TRY_CAST(timestamp AS BIGINT) AS unix_seconds,
        TRY_CAST(rating AS DOUBLE) AS rating
    FROM read_csv(?, header = true, nullstr = '')
)
SELECT
    STRFTIME(TO_TIMESTAMP(unix_seconds), '%Y-%m') AS month_utc,
    COUNT(*) AS rating_count,
    COUNT(DISTINCT user_id) AS active_users,
    AVG(rating) AS mean_rating
FROM ratings
WHERE unix_seconds IS NOT NULL
  AND rating IS NOT NULL
GROUP BY month_utc
ORDER BY month_utc;
