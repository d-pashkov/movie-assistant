"""кеш истории для повторных запросов хранит только массивы NumPy без pickle"""

from hashlib import (
    file_digest,
    sha256,
)
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from movie_assistant.datasets.ranking import (
    PreparedYear,
    load_ratings,
    prepare_year,
)
from movie_assistant.models.hybrid import Ranking


# версию меняем вместе с форматом кеша, а код и CSV проверяем по хешу
CACHE_VERSION = 1


def cache_path(
        folder: Path,
        year: int
) -> Path:

    return folder / ".cache" / f"ranking-{year}.npz"


def _fingerprint(
        folder: Path,
        year: int
) -> str:

    root = Path(__file__).resolve().parents[1]
    digest = sha256(f"{CACHE_VERSION}:{year}".encode())

    for path in (
        folder / "movies.csv",
        folder / "ratings.csv",
        root / "datasets/catalog.py",
        root / "datasets/data.py",
        root / "datasets/ranking.py",
        root / "datasets/content_data.py",
        root / "models/als.py",
        root / "models/hybrid.py",
    ):
        with path.open("rb") as stream:
            digest.update(
                file_digest(
                    stream,
                    "sha256",
                ).digest()
            )

    return digest.hexdigest()


def _write(
        path: Path,
        key: str,
        data: PreparedYear
) -> None:

    arrays = {
        "fingerprint": np.array(key),
        "ids": np.asarray(
            data.catalog.ids,
            dtype=np.int64,
        ),
        "popularity": data.catalog.popularity,
        "means": data.means,
        "ages": data.ages,
        "users": data.users.to_records(),
        "events": data.events.to_records(index=False),
        "viewer_ids": data.viewer_ids,
        "user_factors": data.user_factors,
        "item_factors": data.item_factors,
    }

    for name, matrix in (
        ("audience", data.audience),
        ("viewers", data.viewers),
        ("content", data.content),
    ):
        arrays[name + "_shape"] = np.asarray(matrix.shape)
        arrays[name + "_data"] = matrix.data
        arrays[name + "_indices"] = matrix.indices
        arrays[name + "_indptr"] = matrix.indptr

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with NamedTemporaryFile(
        dir=path.parent,
        delete=False,
    ) as stream:
        temp = Path(stream.name)

        try:
            np.savez(
                stream,
                allow_pickle=False,
                **arrays,
            )

            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _matrix(
        archive: np.lib.npyio.NpzFile,
        name: str
) -> csr_matrix:

    matrix = csr_matrix(
        (
            archive[name + "_data"],
            archive[name + "_indices"],
            archive[name + "_indptr"],
        ),
        shape=tuple(archive[name + "_shape"]),
    )

    matrix.check_format(full_check=True)

    return matrix


def _read(
        path: Path,
        key: str,
        year: int
) -> PreparedYear | None:

    try:
        with (
            path.open("rb") as stream,
            np.load(
                stream,
                allow_pickle=False,
            ) as archive,
        ):
            if archive["fingerprint"].item() != key:
                return None

            return PreparedYear(
                year=year,
                catalog=Ranking(
                    archive["ids"].tolist(),
                    archive["popularity"],
                ),
                means=archive["means"],
                ages=archive["ages"],
                users=pd.DataFrame.from_records(
                    archive["users"],
                    index="uid",
                ),
                events=pd.DataFrame.from_records(archive["events"]),
                audience=_matrix(
                    archive,
                    "audience",
                ),
                viewers=_matrix(
                    archive,
                    "viewers",
                ),
                viewer_ids=archive["viewer_ids"],
                user_factors=archive["user_factors"],
                item_factors=archive["item_factors"],
                content=_matrix(
                    archive,
                    "content",
                ),
            )
    except (
        OSError,
        EOFError,
        BadZipFile,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
    ):
        # если кеш повреждён, load_year заново соберёт срез из CSV
        return None


def load_year(
        folder: Path,
        year: int
) -> tuple[PreparedYear, bool]:
    """сверяем хеш, даже если размер и время изменения файла совпадают"""

    path = cache_path(
        folder,
        year,
    )

    key = _fingerprint(
        folder,
        year,
    )

    cached = _read(
        path,
        key,
        year,
    )

    if cached is not None:
        return cached, True

    with duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "2GB",
        }
    ) as db:
        load_ratings(
            db,
            folder / "ratings.csv",
        )

        prepared = prepare_year(
            db,
            folder,
            year,
        )

    if key != _fingerprint(
        folder,
        year,
    ):
        raise ValueError(
            "Исходные файлы изменились во время подготовки. Повторите запуск."
        )

    _write(
        path,
        key,
        prepared,
    )

    return prepared, False
