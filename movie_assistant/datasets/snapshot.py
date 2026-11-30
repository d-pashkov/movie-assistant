"""срез MovieLens на дату выдачи, включая фильмы без оценок"""

from collections import (
    Counter,
    defaultdict,
)
from datetime import (
    UTC,
    datetime,
)
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from movie_assistant.datasets.content_data import build_content_index
from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    read_movies_base,
    read_ratings_batches,
)
from movie_assistant.models.hybrid import (
    Ranking,
    audience_matrix,
    content_matrix,
)


class Snapshot(NamedTuple):
    catalog: Ranking
    content: csr_matrix
    features: list[str]
    audience: csr_matrix
    rated: dict[int, set[int]]
    liked: dict[int, set[int]]
    future: dict[int, set[int]]


def prepare_snapshot(
        folder: Path,
        users: set[int],
        start: int,
        end: int,
        batch_size: int = 262_144
) -> Snapshot:

    if start >= end or batch_size <= 0:
        raise ValueError("Проверьте границы периода и размер порции")

    year = datetime.fromtimestamp(
        start,
        UTC,
    ).year

    # в MovieLens нет точной даты выхода и состава каталога на день выдачи
    genres = {
        movie["movie_id"]: movie["genres"]
        for movie in read_movies_base(str(folder / "movies.csv"))
        if movie["year"] is not None and movie["year"] < year
    }

    ids = sorted(genres)

    counts: Counter[int] = Counter()
    rated: dict[int, set[int]] = defaultdict(set)
    liked: dict[int, set[int]] = defaultdict(set)
    future: dict[int, set[int]] = defaultdict(set)

    requested_ids = list(users)
    edges: list[np.ndarray] = []

    ratings_path = str(folder / "ratings.csv")

    for batch in read_ratings_batches(
        ratings_path,
        batch_size,
        include_user_id=True,
    ):
        past = batch["timestamp"] < start
        positive = batch["rating"] >= RATING_THRESHOLD

        movie_counts = batch.loc[past, "movieId"].value_counts(sort=False)
        counts.update(movie_counts.to_dict())

        edges.append(
            batch.loc[past & positive, ["movieId", "userId"]].to_numpy(
                dtype=np.int64
            )
        )

        requested = batch["userId"].isin(requested_ids)

        sample = batch.loc[
            requested & (batch["timestamp"] < end),
            ["userId", "movieId", "timestamp", "rating"],
        ]

        for user, movie, stamp, rating in sample.itertuples(
            index=False,
            name=None,
        ):
            if stamp < start:
                rated[user].add(movie)

                if rating >= RATING_THRESHOLD and movie in genres:
                    liked[user].add(movie)
            elif rating >= RATING_THRESHOLD:
                future[user].add(movie)

    popularity = np.array(
        [counts[mid] for mid in ids],
        dtype=np.int64,
    )

    catalog = Ranking(
        ids,
        popularity,
    )

    pairs = (
        np.concatenate(edges)
        if edges
        else np.empty(
            (0, 2),
            dtype=np.int64,
        )
    )

    del edges

    audience = _build_audience_matrix(
        ids,
        pairs,
    )

    index = build_content_index(
        genres,
        {},
    )

    return Snapshot(
        catalog=catalog,
        content=content_matrix(
            ids,
            index,
        ),
        features=list(index.movies_by_feature),
        audience=audience,
        rated=dict(rated),
        liked=dict(liked),
        future=dict(future),
    )


def _build_audience_matrix(
        ids: list[int],
        pairs: np.ndarray
) -> csr_matrix:

    keys = np.asarray(
        ids,
        dtype=np.int64,
    )

    mask = np.isin(
        pairs[:, 0],
        keys,
    )

    rows = np.searchsorted(
        keys,
        pairs[mask, 0],
    )

    return audience_matrix(
        rows,
        pairs[mask, 1],
        len(ids),
    )
