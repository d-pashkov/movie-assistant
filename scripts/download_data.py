"""загрузка и проверка трёх CSV MovieLens 32M без замены локальных файлов"""

import argparse
from hashlib import (
    file_digest,
    sha256,
)
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO
from urllib.request import urlopen
from zipfile import (
    BadZipFile,
    ZipFile,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"

ARCHIVE_SHA256 = (
    "e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee"
)

CSV_SHA256 = {
    "links.csv": "ef17da7710be76f7d510d5768d1b61826e3af4bf57812b9ca377e4c912123b22",
    "movies.csv": "b37ca1abc7798de741138ed252b62f69f7e37c84b8a8fab1b82d409b4c6c5cc2",
    "ratings.csv": "91159850e41ee59c86231165a688709647e2726cab2e7ba9faf04001bd5261ee",
}

CHUNK_SIZE = 1024 * 1024


def verify(
        path: Path,
        expected: str
) -> None:

    with path.open("rb") as source:
        digest = file_digest(
            source,
            "sha256",
        ).hexdigest()

    if digest != expected:
        raise ValueError(
            f"SHA-256 не совпадает для {path}. Проверьте файл или переместите его."
        )


def copy_checked(
        source: IO[bytes],
        target: Path,
        expected: str
) -> None:

    digest = sha256()

    with target.open("xb") as output:
        while chunk := source.read(CHUNK_SIZE):
            digest.update(chunk)
            output.write(chunk)

    if digest.hexdigest() != expected:
        raise ValueError(
            f"SHA-256 не совпадает для {target.name}. Проверьте источник."
        )


def prepare_data(
        folder: Path,
        archive: Path | None = None
) -> None:

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    missing = []

    for name, expected in CSV_SHA256.items():
        path = folder / name

        if path.is_file():
            verify(
                path,
                expected,
            )
        elif path.exists() or path.is_symlink():
            raise FileExistsError(f"Путь занят: {path}")
        else:
            missing.append(name)

    if not missing:
        return

    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)

        if archive is None:
            archive = staging / "ml-32m.zip"

            print(
                f"Загрузка {URL}…",
                flush=True,
            )

            with urlopen(
                URL,
                timeout=60,
            ) as response:
                copy_checked(
                    response,
                    archive,
                    ARCHIVE_SHA256,
                )
        else:
            verify(
                archive,
                ARCHIVE_SHA256,
            )

        with ZipFile(archive) as dataset:
            for name in missing:
                with dataset.open(f"ml-32m/{name}") as source:
                    copy_checked(
                        source,
                        staging / name,
                        CSV_SHA256[name],
                    )

        for name in missing:
            (folder / name).hardlink_to(staging / name)


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--archive",
        type=Path,
        help="Локальный файл ml-32m.zip",
    )

    args = parser.parse_args()

    try:
        prepare_data(
            DATA_DIR,
            args.archive,
        )
    except (OSError, ValueError, BadZipFile, KeyError) as error:
        parser.exit(
            1,
            f"Не удалось подготовить MovieLens: {error}\n",
        )

    print(f"Проверены movies.csv, ratings.csv и links.csv в {DATA_DIR}")


if __name__ == "__main__":
    main()
