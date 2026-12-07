"""нейросеть для повторного ранжирования по признакам пары зритель–фильм"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from movie_assistant.datasets.ranking import Window
from movie_assistant.models.reranking import (
    FEATURES,
    labels,
    validation_ndcg,
)


@dataclass
class NeuralScorer:
    model: Any
    means: np.ndarray
    scales: np.ndarray
    best_epoch: int
    best_ndcg: float

    def scores(
            self,
            frame: pd.DataFrame
    ) -> np.ndarray:

        torch = _torch()

        values = _features(
            frame,
            self.means,
            self.scales,
        )

        self.model.eval()

        with torch.no_grad():
            return (
                self.model(torch.from_numpy(values)).squeeze(1).cpu().numpy()
            )

    def save(
            self,
            path: Path
    ) -> None:

        torch = _torch()

        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "means": torch.from_numpy(self.means),
                "scales": torch.from_numpy(self.scales),
                "features": FEATURES,
                "best_epoch": self.best_epoch,
                "best_ndcg": self.best_ndcg,
            },
            path,
        )


def _torch() -> Any:

    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "Установите PyTorch командой uv sync --locked --extra neural"
        ) from error

    return torch


def _features(
        frame: pd.DataFrame,
        means: np.ndarray,
        scales: np.ndarray
) -> np.ndarray:

    values = frame[FEATURES].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    values[~np.isfinite(values)] = np.nan
    missing = np.isnan(values)

    values[missing] = np.broadcast_to(
        means,
        values.shape,
    )[missing]

    values -= means
    values /= scales

    return np.ascontiguousarray(
        values,
        dtype=np.float32,
    )


def _new_model(
        torch: Any
) -> Any:

    return torch.nn.Sequential(
        torch.nn.Linear(
            len(FEATURES),
            32,
        ),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(
            32,
            16,
        ),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(
            16,
            1,
        ),
    )


def fit_neural(
        train: Window,
        validation: Window,
        *,
        max_epochs: int = 30,
        patience: int = 5,
        batch_size: int = 1024,
        learning_rate: float = 0.001,
        seed: int = 17
) -> NeuralScorer:

    torch = _torch()

    if max_epochs <= 0 or patience <= 0 or batch_size <= 0:
        raise ValueError(
            "Число эпох, лимит ожидания и размер батча должны быть положительными"
        )

    if train.year >= validation.year:
        raise ValueError("Обучение должно предшествовать валидации")

    if train.candidates.empty or validation.candidates.empty:
        raise ValueError("Для обучения и валидации нужны кандидаты")

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "Скорость обучения должна быть конечной и положительной"
        )

    # Одни и те же параметры заменяют пропуски на обучении и при выдаче.
    raw = train.candidates[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    center = raw.mean().fillna(0.0)

    means = center.to_numpy(dtype=np.float32)

    scales = np.array(
        raw.fillna(center).std(ddof=0),
        dtype=np.float32,
    )

    scales[scales == 0] = 1.0

    x = _features(
        train.candidates,
        means,
        scales,
    )

    y = labels(train).astype(np.float32)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _new_model(torch)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
        )

        loss_fn = torch.nn.BCEWithLogitsLoss()
        features = torch.from_numpy(x)
        targets = torch.from_numpy(y[:, None])
        generator = torch.Generator().manual_seed(seed)
        best_state = None
        best_epoch = 0
        best_ndcg = -np.inf
        stale_epochs = 0

        for epoch in range(1, max_epochs + 1):
            model.train()

            order = torch.randperm(
                len(x),
                generator=generator,
            )

            for start in range(0, len(x), batch_size):
                positions = order[start : start + batch_size]
                optimizer.zero_grad()

                loss = loss_fn(
                    model(features[positions]),
                    targets[positions],
                )

                loss.backward()
                optimizer.step()

            scorer = NeuralScorer(
                model,
                means,
                scales,
                epoch,
                0.0,
            )

            score = validation_ndcg(
                validation,
                scorer.scores(validation.candidates),
            )

            if score > best_ndcg:
                best_ndcg = score
                best_epoch = epoch

                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }

                stale_epochs = 0
            else:
                stale_epochs += 1

            if stale_epochs >= patience:
                break

        if best_state is None:
            raise RuntimeError("Обучение не сохранило состояние модели")

        model.load_state_dict(best_state)

    return NeuralScorer(
        model,
        means,
        scales,
        best_epoch,
        float(best_ndcg),
    )


def load_neural(
        path: Path
) -> NeuralScorer:

    torch = _torch()

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["features"] != FEATURES:
        raise ValueError("Набор или порядок признаков модели изменился")

    with torch.random.fork_rng(devices=[]):
        model = _new_model(torch)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return NeuralScorer(
        model=model,
        means=checkpoint["means"].numpy(),
        scales=checkpoint["scales"].numpy(),
        best_epoch=int(checkpoint["best_epoch"]),
        best_ndcg=float(checkpoint["best_ndcg"]),
    )
