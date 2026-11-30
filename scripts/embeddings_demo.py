from argparse import ArgumentParser

import numpy as np

from movie_assistant.datasets.content_data import build_content_index
from movie_assistant.datasets.embeddings import load_example
from movie_assistant.models.content_recommendations import (
    build_content_profile,
    score_content_candidates,
)
from movie_assistant.models.embedding_recommendations import (
    build_embedding_profile,
    score_embedding_candidates,
)


def main() -> None:

    parser = ArgumentParser()

    parser.add_argument(
        "step",
        choices=("data", "profile", "scores"),
    )

    parser.add_argument(
        "--history",
        choices=("both", "jumanji", "empty"),
        default="both",
    )

    args = parser.parse_args()

    texts, vectors = load_example()

    liked, rated = {862, 8844}, {862, 8844, 9087}

    if args.history == "jumanji":
        liked = {8844}
    elif args.history == "empty":
        liked = set()

    candidates = sorted(texts.keys() - rated)

    print(
        "cards, vectors, dim:",
        len(texts),
        len(vectors),
        vectors[862].size,
    )

    print(
        "liked, rated:",
        sorted(liked),
        sorted(rated),
    )

    print(
        "candidates:",
        candidates,
    )

    index = build_content_index(
        {key: [] for key in texts},
        texts,
    )

    words = build_content_profile(
        liked,
        index,
    )

    lexical = score_content_candidates(
        words,
        rated,
        index,
    )

    for key in candidates:
        shared = sorted(words.keys() & index.vectors_by_movie[key].keys())
        score = lexical.get(key, 0.0) if words and texts[key] else None

        print(
            "TF-IDF",
            key,
            None if score is None else round(score, 6),
            shared,
        )

    if args.step == "data":
        return

    profile = build_embedding_profile(
        liked,
        vectors,
    )

    if profile is None:
        print("profile: None")
    else:
        print(
            "profile:",
            profile.shape,
            round(float(np.linalg.norm(profile)), 6),
            [
                round(float(value), 6)
                for value in profile[:3]
            ],
        )

    if args.step == "profile":
        return

    scores = score_embedding_candidates(
        profile,
        rated,
        vectors,
    )

    expected_ids = vectors.keys() - rated if profile is not None else set()

    if scores.keys() != expected_ids:
        raise ValueError(
            f"Ожидались баллы для {sorted(expected_ids)}, получены {sorted(scores)}"
        )

    for key in sorted(
        scores,
        key=lambda key: (-scores[key], key),
    ):
        print(
            "embedding",
            key,
            round(scores[key], 6),
        )

    print(
        "without score:",
        sorted(set(candidates) - scores.keys()),
    )


if __name__ == "__main__":
    main()
