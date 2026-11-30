"""чтение описаний из примера и проверка векторов фильмов"""

import json

import numpy as np
from numpy.typing import NDArray

from movie_assistant import ROOT


def load_example() -> tuple[dict[int, str], dict[int, NDArray[np.float64]]]:

    folder = ROOT / "examples/embeddings"
    cards = json.loads((folder / "cards.json").read_text(encoding="utf-8"))

    texts = {
        int(key): text
        for key, text in cards.items()
    }

    raw = json.loads((folder / "vectors.json").read_text(encoding="utf-8"))

    vectors = {
        int(key): np.array(
            row,
            dtype=np.float64,
        )
        for key, row in raw.items()
    }

    if vectors.keys() != {
        key
        for key, text in texts.items()
        if text
    }:
        raise ValueError("Проверь соответствие текстов и векторов")

    for vector in vectors.values():
        if (
            vector.shape != (512,) or
            not np.isclose(
                np.linalg.norm(vector),
                1,
                atol=1e-10,
                rtol=0,
            )
        ):
            raise ValueError("Нужны единичные векторы из 512 чисел")

        vector.flags.writeable = False

    return texts, vectors
