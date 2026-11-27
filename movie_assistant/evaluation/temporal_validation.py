"""выборка зрителей по истории оценок до даты выдачи"""

from typing import NamedTuple


from movie_assistant.evaluation.comparison import SHORT_HISTORY_LIMIT
from movie_assistant.datasets.data import (
    read_ratings_batches,
    RATING_THRESHOLD,
)


class HistorySample(NamedTuple):
    population: int
    users: set[int]


def history_groups(
        path: str,
        history_end: int,
        batch_size: int = 262_144
) -> dict[str, set[int]]:

    known: set[int] = set()
    liked_by_user: dict[int, set[int]] = {}

    for batch in read_ratings_batches(
        path,
        batch_size,
        include_user_id=True,
    ):
        history = batch["timestamp"] < history_end
        known.update(batch.loc[history, "userId"].unique().tolist())

        positive = batch.loc[
            history & (batch["rating"] >= RATING_THRESHOLD),
            ["userId", "movieId"],
        ]

        for user_id, movie_id in positive.itertuples(
            index=False,
            name=None,
        ):
            if user_id not in liked_by_user:
                liked_by_user[user_id] = set()

            liked = liked_by_user[user_id]

            if len(liked) <= SHORT_HISTORY_LIMIT:
                liked.add(movie_id)

    short = {
        user_id
        for user_id, liked in liked_by_user.items()
        if len(liked) <= SHORT_HISTORY_LIMIT
    }

    return {
        "cold": known.difference(liked_by_user),
        "short": short,
        "long": liked_by_user.keys() - short,
    }
