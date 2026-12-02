WITH ratings AS (
    SELECT
        TRY_CAST(movieId AS BIGINT) AS movie_id,
        TRY_CAST(rating AS DOUBLE) AS rating
    FROM read_csv(?, header = true, nullstr = '')
),
movie_stats AS (
    SELECT
        movie_id,
        COUNT(*) AS rating_count,
        AVG(rating) AS mean_rating
    FROM ratings
    WHERE movie_id IS NOT NULL
      AND rating IS NOT NULL
    GROUP BY movie_id
),
genre_rows AS (
    SELECT
        TRY_CAST(movieId AS BIGINT) AS movie_id,
        title,
        UNNEST(STRING_SPLIT(genres, '|')) AS genre
    FROM read_csv(?, header = true, nullstr = '')
    WHERE genres IS NOT NULL
      AND genres <> ''
      AND genres <> '(no genres listed)'
),
ranked AS (
    SELECT
        g.genre,
        m.movie_id,
        g.title,
        m.rating_count,
        m.mean_rating,
        ROW_NUMBER() OVER (
            PARTITION BY g.genre
            ORDER BY m.mean_rating DESC, m.rating_count DESC, m.movie_id ASC
        ) AS genre_rank
    FROM genre_rows g
    JOIN movie_stats m USING (movie_id)
    WHERE m.rating_count >= ?
)
SELECT
    genre,
    genre_rank,
    movie_id,
    title,
    rating_count,
    mean_rating
FROM ranked
WHERE genre_rank <= 10
ORDER BY genre ASC, genre_rank ASC;
