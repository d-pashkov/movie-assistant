from movie_assistant.datasets.data import (
    read_ratings_batches,
    RATING_THRESHOLD,
)
from movie_assistant.schemas import UserRatings


def collect_user_history(
        path: str,
        batch_size: int,
        user_ids: set[int],
        timestamp_cutoff: int
) -> dict[int, UserRatings]:

    user_history: dict[int, UserRatings] = {
        user_id: {
            "ratings": [],
            "rated_movie_ids": set(),
            "high_rated_movie_ids": set(),
        }
        for user_id in user_ids
    }

    if len(user_ids) == 0:
        return user_history

    user_ids_list = list(user_ids)

    for ratings_df in read_ratings_batches(
        path,
        batch_size,
        include_user_id=True,
    ):
        events = ratings_df.loc[
            (ratings_df["userId"].isin(user_ids_list))
            & (ratings_df["timestamp"] < timestamp_cutoff),
            ["userId", "movieId", "rating", "timestamp"],
        ]

        for user_id, movie_id, rating, timestamp in events.itertuples(
            index=False,
            name=None,
        ):
            user_data = user_history[user_id]

            user_data["ratings"].append(
                {
                    "user_id": user_id,
                    "movie_id": movie_id,
                    "rating": rating,
                    "timestamp": timestamp,
                }
            )

            user_data["rated_movie_ids"].add(movie_id)

            if rating >= RATING_THRESHOLD:
                user_data["high_rated_movie_ids"].add(movie_id)

    return user_history
