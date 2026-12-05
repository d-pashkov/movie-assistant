"""замеры отбора топ-5 и поиска кандидатов на готовом срезе"""

from argparse import ArgumentParser
from collections.abc import Callable
from cProfile import Profile
from itertools import islice
import json
from pathlib import Path
from pstats import Stats
from statistics import median
from time import perf_counter
from timeit import repeat
from typing import TypedDict

import numpy as np

from movie_assistant import ROOT
from movie_assistant.datasets.ranking import (
    _top_neighbors,
    personal_candidates,
)
from movie_assistant.datasets.ranking_cache import load_year
from scripts.profile_knn import peak_rss_bytes


def _median_us(
        action: Callable[[], object],
        number: int
) -> float:

    return (
        1e6
        * median(
            repeat(
                action,
                number=number,
                repeat=5,
            )
        )
        / number
    )


def benchmark(
        size: int
) -> dict[str, float]:
    """отдельно замеряем чтение истории и отбор топ-5 на готовых данных"""

    if size < 1:
        raise ValueError("Нужен положительный размер")

    rng = np.random.default_rng(42)
    ids = rng.permutation(size)

    values = (
        rng.integers(
            1,
            100,
            size=size,
        )
        / 100
    )

    history = dict.fromkeys(ids.tolist())

    def full_sort() -> list[tuple[int, float]]:

        return [
            (int(ids[i]), float(values[i]))
            for i in np.lexsort((ids, -values))[:5]
        ]

    if (
        list(history)[:5] != list(
            islice(
                history,
                5,
            )
        ) or
        full_sort() != _top_neighbors(
            ids,
            values,
            5,
        )
    ):
        raise AssertionError("Разные результаты на одинаковых входах")

    return {
        "list_slice_us": _median_us(
            lambda: list(history)[:5],
            1000,
        ),
        "islice_us": _median_us(
            lambda: list(
                islice(
                    history,
                    5,
                )
            ),
            1000,
        ),
        "full_sort_us": _median_us(
            full_sort,
            100,
        ),
        "partial_us": _median_us(
            lambda: _top_neighbors(
                ids,
                values,
                5,
            ),
            100,
        ),
    }


class ProfileReport(TypedDict):
    year: int
    profiles: int
    cache_hit: bool
    preparation_s: float
    candidate_rows: int
    generation_s: list[float]
    cumulative_s: dict[str, float]
    peak_rss_bytes: int | None


def profile_year(
        folder: Path,
        year: int,
        profiles: int
) -> ProfileReport:

    if profiles < 1:
        raise ValueError("Нужен хотя бы один профиль")

    started = perf_counter()

    data, hit = load_year(
        folder,
        year,
    )

    preparation = perf_counter() - started

    selected = (
        np.random.default_rng(42)
        .choice(
            data.users.index.to_numpy(),
            size=min(profiles, len(data.users)),
            replace=False,
        )
        .tolist()
    )

    if not selected:
        raise ValueError("Нет активных зрителей")

    def generate() -> int:

        return sum(
            len(
                personal_candidates(
                    data,
                    uid,
                    set(),
                )
            )
            for uid in sorted(selected)
        )

    times = repeat(
        generate,
        number=1,
        repeat=3,
    )

    profiler = Profile()
    rows = profiler.runcall(generate)

    stats = Stats(profiler).get_stats_profile().func_profiles

    return {
        "year": year,
        "profiles": len(selected),
        "cache_hit": hit,
        "preparation_s": preparation,
        "candidate_rows": rows,
        "generation_s": times,
        "cumulative_s": {
            name: stats[name].cumtime
            for name in (
                "personal_candidates",
                "candidate_frame",
                "knn_scores",
                "_top_neighbors",
            )
            if name in stats
        },
        "peak_rss_bytes": peak_rss_bytes(),
    }


def main() -> None:

    parser = ArgumentParser(description=__doc__)

    parser.add_argument(
        "--profiles",
        type=int,
        help="Дополнительно измерить отбор на MovieLens",
    )

    parser.add_argument(
        "--year",
        type=int,
        choices=[2020, 2021, 2022],
        default=2022,
    )

    args = parser.parse_args()

    report: dict[str, object] = {
        "microseconds": {
            str(n): benchmark(n)
            for n in (10, 100, 1000, 10000)
        }
    }

    if args.profiles is not None:
        report["movielens"] = profile_year(
            ROOT / "data",
            args.year,
            args.profiles,
        )

    print(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
