"""годовые срезы для ранжирования, где будущие оценки задают только метки"""

from dataclasses import dataclass
from datetime import (
    UTC,
    datetime,
)
from itertools import islice
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from movie_assistant.datasets.content_data import build_content_index
from movie_assistant.datasets.data import (
    RATING_THRESHOLD,
    read_movies_base,
)
from movie_assistant.models.als import fit_als
from movie_assistant.models.hybrid import (
    Ranking,
    audience_matrix,
    blend,
    content_matrix,
    similarities,
)
from movie_assistant.models.recommendations import score_neighbors


@dataclass
class Window:
    year: int
    candidates: pd.DataFrame
    targets: dict[int, set[int]]
    liked_counts: dict[int, int]
    catalog: Ranking
    generation_ms: list[float]
    preparation_s: float


def load_ratings(
        db: duckdb.DuckDBPyConnection,
        path: Path
) -> None:

    db.execute(
        """
            CREATE TEMP TABLE ratings AS
            SELECT
                userId::INTEGER AS uid,
                movieId::INTEGER AS mid,
                rating::FLOAT AS rating,
                timestamp::BIGINT AS stamp
            FROM read_csv(?, header=true)
        """,
        [str(path)],
    )


@dataclass
class PreparedYear:
    """данные до начала года без будущих целей и личных запретов"""

    year: int
    catalog: Ranking
    means: np.ndarray
    ages: np.ndarray
    users: pd.DataFrame
    events: pd.DataFrame
    audience: csr_matrix
    viewers: csr_matrix
    viewer_ids: np.ndarray
    user_factors: np.ndarray
    item_factors: np.ndarray
    content: csr_matrix

    def __post_init__(self) -> None:

        self.genres = self.content.copy()
        self.genres.data.fill(1)

        self.cold = np.diff(self.audience.indptr) == 0


def _top_neighbors(
        ids: np.ndarray,
        values: np.ndarray,
        k: int
) -> list[tuple[int, float]]:
    """при равных баллах на границе топ-k выбираем меньшие ID"""

    if len(ids) > k:
        boundary = np.partition(
            values,
            -k,
        )[-k]

        better = np.flatnonzero(values > boundary)
        ties = np.flatnonzero(values == boundary)
        need = k - len(better)

        if len(ties) > need:
            ties = ties[
                np.argpartition(
                    ids[ties],
                    need - 1,
                )[:need]
            ]

        chosen = np.concatenate((better, ties))
        ids, values = ids[chosen], values[chosen]

    return [
        (int(ids[i]), float(values[i]))
        for i in np.lexsort((ids, -values))
    ]


def knn_scores(
        audience: csr_matrix,
        viewers: csr_matrix,
        sources: list[int],
        blocked: set[int],
        k: int = 5
) -> dict[int, float]:
    """считаем баллы как в score_profile, но по номерам строк матрицы"""

    if k <= 0:
        raise ValueError("k должно быть положительным")

    if not sources:
        return {}

    products = (audience[sources] @ viewers).tocsr()

    allowed = np.ones(
        len(audience.indptr) - 1,
        dtype=bool,
    )

    allowed[list(blocked)] = False

    neighbors = {}

    for i, source in enumerate(sources):
        start, end = products.indptr[i : i + 2]
        ids = products.indices[start:end]
        values = products.data[start:end]

        keep = allowed[ids] & (ids != source)

        neighbors[source] = _top_neighbors(
            ids[keep],
            values[keep],
            k,
        )

    scores = score_neighbors(
        neighbors,
        k,
        include_contributions=False,
    )

    return {
        key: value["score"]
        for key, value in scores.items()
    }


def _movie_stats(
        db: duckdb.DuckDBPyConnection,
        start: int,
        ids: list[int]
) -> pd.DataFrame:

    stats = db.execute(
        """
            SELECT
                mid,
                count(*) AS n,
                avg(rating) AS avg_rating
            FROM ratings
            WHERE stamp < ?
            GROUP BY mid
        """,
        [start],
    ).df()

    return stats.set_index("mid").reindex(ids)


def _active_users(
        db: duckdb.DuckDBPyConnection,
        start: int
) -> pd.DataFrame:

    active_since = start - 90 * 86_400

    users = db.execute(
        """
            SELECT
                uid,
                count(*) AS activity,
                avg(rating) AS avg_rating,
                max(stamp) AS last_seen
            FROM ratings
            WHERE stamp < ?
            GROUP BY uid
            HAVING max(stamp) >= ?
            ORDER BY uid
        """,
        [start, active_since],
    ).df()

    return users.set_index("uid")


def _select_users(
        users: pd.DataFrame,
        sample: int,
        seed: int,
        user_id: int | None
) -> list[int]:

    if user_id is not None:
        if user_id not in users.index:
            raise ValueError(
                "Нет оценок этого зрителя за 90 дней до выбранной даты"
            )

        return [user_id]

    if users.empty:
        raise ValueError("Нет активных зрителей до границы")

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        users.index.to_numpy(),
        size=min(sample, len(users)),
        replace=False,
    )

    return sorted(selected.tolist())


def _load_histories(
        db: duckdb.DuckDBPyConnection,
        start: int
) -> pd.DataFrame:

    return db.execute(
        """
            SELECT
                uid,
                mid,
                rating
            FROM ratings
            JOIN recipients USING (uid)
            WHERE stamp < ?
            ORDER BY uid, stamp DESC, mid, rating DESC
        """,
        [start],
    ).df()


def _history(
        data: PreparedYear,
        uid: int
) -> tuple[set[int], dict[int, None]]:

    # SQL сортирует оценки по uid, внутри каждого uid — от новых к старым
    keys = data.events.uid.to_numpy()
    left = keys.searchsorted(uid)

    right = keys.searchsorted(
        uid,
        side="right",
    )

    rows = data.events.iloc[left:right]

    positions = data.catalog.positions

    liked = dict.fromkeys(
        positions[mid]
        for mid in rows.mid[rows.rating >= RATING_THRESHOLD]
        if mid in positions
    )

    return set(rows.mid), liked


def _load_audience(
        db: duckdb.DuckDBPyConnection,
        start: int,
        ids: list[int]
) -> tuple[csr_matrix, np.ndarray]:

    edges = db.execute(
        """
            SELECT
                mid,
                uid
            FROM ratings
            JOIN available USING (mid)
            WHERE stamp < ?
                AND rating >= ?
        """,
        [start, RATING_THRESHOLD],
    ).fetchnumpy()

    # порядок ID должен совпадать с порядком столбцов в audience_matrix
    viewer_ids = np.unique(edges["uid"])

    audience = audience_matrix(
        np.searchsorted(
            ids,
            edges["mid"],
        ),
        np.asarray(
            edges["uid"],
            dtype=np.int64,
        ),
        len(ids),
    )

    return audience, viewer_ids


def _load_targets(
        db: duckdb.DuckDBPyConnection,
        start: int,
        end: int,
        rated: dict[int, set[int]]
) -> dict[int, set[int]]:

    future = db.execute(
        """
            SELECT
                uid,
                mid
            FROM ratings
            JOIN recipients USING (uid)
            JOIN available USING (mid)
            WHERE stamp >= ?
                AND stamp < ?
                AND rating >= ?
        """,
        [start, end, RATING_THRESHOLD],
    ).fetchall()

    targets = {uid: set() for uid in rated}

    for uid, mid in future:
        if mid not in rated[uid]:
            targets[uid].add(mid)

    return targets


def _start(
        year: int
) -> int:

    return int(
        datetime(
            year,
            1,
            1,
            tzinfo=UTC,
        ).timestamp()
    )


def prepare_year(
        db: duckdb.DuckDBPyConnection,
        folder: Path,
        year: int,
        sample: int | None = None,
        seed: int = 42,
        user_id: int | None = None
) -> PreparedYear:
    """при sample=None берём историю всех активных зрителей"""

    start = _start(year)

    movies = {
        movie["movie_id"]: movie
        for movie in read_movies_base(str(folder / "movies.csv"))
        if movie["year"] is not None and movie["year"] < year
    }

    ids = sorted(movies)

    if not ids:
        raise ValueError("Нет фильмов с известным прошлым годом выхода")

    stats = _movie_stats(
        db,
        start,
        ids,
    )

    popularity = stats.n.fillna(0).to_numpy(dtype=np.int64)

    catalog = Ranking(
        ids,
        popularity,
    )

    means = stats.avg_rating.to_numpy(dtype=float)

    ages = np.array([
        year - int(movies[mid]["year"] or 0)
        for mid in ids
    ])

    users = _active_users(
        db,
        start,
    )

    selected = (
        users.index.tolist()
        if sample is None
        else _select_users(
            users,
            sample,
            seed,
            user_id,
        )
    )

    db.register(
        "recipients",
        pd.DataFrame({"uid": selected}),
    )

    db.register(
        "available",
        pd.DataFrame({"mid": ids}),
    )

    events = _load_histories(
        db,
        start,
    )

    audience, viewer_ids = _load_audience(
        db,
        start,
        ids,
    )

    viewers = audience.T.tocsr()

    user_factors, item_factors = fit_als(
        viewers,
        factors=12,
        iterations=4,
        seed=seed,
    )

    genres_by_movie = {
        mid: movies[mid]["genres"]
        for mid in ids
    }

    content = content_matrix(
        ids,
        build_content_index(
            genres_by_movie,
            descriptions_by_movie={},
        ),
    )

    return PreparedYear(
        year,
        catalog,
        means,
        ages,
        users.loc[selected],
        events,
        audience,
        viewers,
        viewer_ids,
        user_factors,
        item_factors,
        content,
    )


def candidate_frame(
        data: PreparedYear,
        uid: int,
        seen: set[int],
        liked: dict[int, None],
        per_source: int = 40
) -> pd.DataFrame:
    """собираем кандидатов и признаки по истории одного зрителя"""

    catalog = data.catalog
    ids, popularity = catalog.ids, catalog.popularity
    genres = data.genres

    recent = list(
        islice(
            liked,
            5,
        )
    )

    positives = sorted(liked)

    blocked = {
        catalog.positions[mid]
        for mid in seen
        if mid in catalog.positions
    }

    knn = knn_scores(
        data.audience,
        data.viewers,
        sources=recent,
        blocked=blocked,
    )

    words = similarities(
        data.content,
        positives,
    )

    crowd = similarities(
        data.audience,
        positives,
    )

    hybrid = blend(
        words,
        crowd,
        weight=0.25,
    )

    als = np.full(
        len(ids),
        np.nan,
    )

    row = data.viewer_ids.searchsorted(uid)
    if row < len(data.viewer_ids) and data.viewer_ids[row] == uid:
        als = data.item_factors @ data.user_factors[row]
        als[data.cold] = np.nan

    knn_order = sorted(
        knn,
        key=lambda i: (-knn[i], ids[i]),
    )

    pools = {
        "popular": catalog.top(
            popularity.astype(float),
            seen,
            per_source,
        ),
        "content": catalog.top(
            words,
            seen,
            per_source,
        ),
        "audience": catalog.top(
            crowd,
            seen,
            per_source,
        ),
        "hybrid": catalog.top(
            hybrid,
            seen,
            per_source,
        ),
        "als": catalog.top(
            als,
            seen,
            per_source,
        ),
        "knn": [
            ids[i]
            for i in knn_order[:per_source]
        ],
    }

    candidates = sorted(set().union(*pools.values()))

    # для каждого жанра кандидата берём его долю среди любимых фильмов
    # и усредняем эти доли
    rows = np.array(
        [
            catalog.positions[mid]
            for mid in candidates
        ],
        dtype=np.int64,
    )

    shares = np.asarray(genres[positives].sum(axis=0)).ravel() / max(
        1, len(positives)
    )

    affinity = (genres[rows] @ shares) / np.maximum(
        1,
        np.diff(genres[rows].indptr),
    )

    person = data.users.loc[uid]

    frame = pd.DataFrame(
        {
            "uid": uid,
            "mid": candidates,
            "user_mean_rating": person.avg_rating,
            "movie_mean_rating": data.means[rows],
            "movie_popularity": popularity[rows],
            "user_activity": int(person.activity),
            "genre_affinity": affinity,
            "knn_score": [knn.get(i, 0.0) for i in rows],
            "content_score": words[rows],
            "movie_age": data.ages[rows],
            "days_since_last_rating": (_start(data.year) - person.last_seen)
            / 86_400,
            "audience_score": crowd[rows],
            "als_score": als[rows],
            "hybrid_score": hybrid[rows],
        }
    )

    for source, pool in pools.items():
        ranks = {
            mid: rank
            for rank, mid in enumerate(pool, 1)
        }

        frame[source + "_rank"] = [
            ranks.get(mid, 0)
            for mid in candidates
        ]

    return frame


def personal_candidates(
        data: PreparedYear,
        uid: int,
        excluded: set[int]
) -> pd.DataFrame:

    if uid not in data.users.index:
        raise ValueError(
            "Нет оценок этого зрителя за 90 дней до выбранной даты"
        )

    seen, liked = _history(
        data,
        uid,
    )

    return candidate_frame(
        data,
        uid,
        seen | excluded,
        liked,
    )


def build_window(
        db: duckdb.DuckDBPyConnection,
        folder: Path,
        year: int,
        sample: int,
        per_source: int = 40,
        seed: int = 42,
        user_id: int | None = None,
        excluded: set[int] | None = None
) -> Window:
    """собираем кандидатов на начало года и цели за этот год"""

    if sample < 1 or per_source < 5:
        raise ValueError("Нужны зрители и хотя бы пять кандидатов на источник")

    if excluded and user_id is None:
        raise ValueError("Фильтры доступны только для персональной выдачи")

    started = perf_counter()

    data = prepare_year(
        db,
        folder,
        year=year,
        sample=sample,
        seed=seed,
        user_id=user_id,
    )

    preparation = perf_counter() - started

    frames, timings = [], []
    rated, liked_counts = {}, {}

    for uid in data.users.index.tolist():
        tic = perf_counter()

        seen, liked = _history(
            data,
            uid,
        )

        rated[uid] = seen
        liked_counts[uid] = len(liked)

        frame = candidate_frame(
            data,
            uid,
            seen | excluded if excluded else seen,
            liked,
            per_source,
        )

        if frame.empty and user_id is None:
            raise ValueError("У зрителя не осталось доступных фильмов")

        frames.append(frame)
        timings.append((perf_counter() - tic) * 1000)

    if user_id is None:
        targets = _load_targets(
            db,
            _start(year),
            _start(year + 1),
            rated,
        )
    else:
        targets = {user_id: set()}

    return Window(
        year=year,
        candidates=pd.concat(
            frames,
            ignore_index=True,
        ),
        targets=targets,
        liked_counts=liked_counts,
        catalog=data.catalog,
        generation_ms=timings,
        preparation_s=preparation,
    )
