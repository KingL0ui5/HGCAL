from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader

from data import (
    DATA_PATH,
    EventDataset,
    collate_events,
    get_splits_by_file,
)

TRAINING_OUTPUT_DIR = Path("trained_models/training_output")
NORMALIZED_EMBEDDING_LOSSES = frozenset({"infonce"})
ROC_AUC_TAG = "ROC_AUC/validation"


class TrainConfig(BaseModel):
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    n_epochs: int = 50
    log_every: int = 100
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 4


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def batch_to_device(
    batch: dict[str, Tensor],
    device: torch.device,
) -> dict[str, Tensor]:

    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_loader(
    file_paths: list[Path],
    config: TrainConfig,
    pin_memory: bool,
) -> DataLoader:

    has_workers = config.num_workers > 0

    return DataLoader(
        EventDataset(file_paths, seed=config.seed),
        batch_size=config.batch_size,
        collate_fn=collate_events,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        persistent_workers=has_workers,
        prefetch_factor=2 if has_workers else None,
    )


def build_loaders(
    config: TrainConfig,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:

    splits = get_splits_by_file(DATA_PATH, seed=config.seed)
    train_loader = build_loader(splits["train"], config, pin_memory)
    validation_loader = build_loader(splits["val"], config, pin_memory)

    return train_loader, validation_loader


class PairwiseRocAuc:
    """Same-cluster vs different-cluster ROC AUC over hit pairs sampled within events.

    Pairs are scored by negative embedding distance, so an AUC of 1 means every
    same-cluster pair is closer than every different-cluster pair.
    """

    def __init__(
        self,
        normalize: bool,
        pairs_per_event: int = 2048,
        seed: int = 0,
    ) -> None:

        self.normalize = normalize
        self.pairs_per_event = pairs_per_event
        self.generator = torch.Generator().manual_seed(seed)
        self.distances: list[Tensor] = []
        self.is_same_cluster: list[Tensor] = []

    def add(self, embeddings: Tensor, labels: Tensor, event_index: Tensor) -> None:
        points = embeddings.detach().float().cpu()
        labels = labels.cpu()
        event_index = event_index.cpu()

        if self.normalize:
            points = F.normalize(points, p=2, dim=1)

        event_sizes = torch.bincount(event_index)
        event_starts = torch.cumsum(event_sizes, dim=0) - event_sizes
        pair_events = torch.arange(len(event_sizes)).repeat_interleave(
            self.pairs_per_event
        )
        pair_sizes = event_sizes[pair_events]
        pair_starts = event_starts[pair_events]
        first = pair_starts + self.random_offsets(pair_sizes)
        second = pair_starts + self.random_offsets(pair_sizes)
        is_distinct = first != second
        first = first[is_distinct]
        second = second[is_distinct]

        self.distances.append((points[first] - points[second]).norm(dim=1))
        self.is_same_cluster.append(labels[first] == labels[second])

    def random_offsets(self, sizes: Tensor) -> Tensor:
        uniform = torch.rand(len(sizes), generator=self.generator)

        return (uniform * sizes).to(torch.int64)

    def compute(self) -> float:
        if not self.distances:
            return float("nan")

        is_same_cluster = torch.cat(self.is_same_cluster).numpy().astype(np.int64)
        distances = torch.cat(self.distances).numpy().astype(np.float64)

        if is_same_cluster.min() == is_same_cluster.max():
            return float("nan")

        return float(roc_auc_score(is_same_cluster, -distances))


def plot_losses(
    train_losses: list[float],
    validation_losses: list[float],
    path: Path,
    learning_rates: list[float] | None = None,
    validation_roc_aucs: list[float] | None = None,
) -> None:

    epochs = range(1, len(train_losses) + 1)
    n_columns = 2 if validation_roc_aucs else 1
    n_rows = 2 if learning_rates else 1
    fig = plt.figure(figsize=(6 * n_columns, 6 if learning_rates else 4))
    grid = fig.add_gridspec(
        n_rows, n_columns, height_ratios=(2, 1) if learning_rates else None
    )

    loss_ax = fig.add_subplot(grid[0, 0])
    loss_ax.plot(epochs, train_losses, marker="o", label="train")
    loss_ax.plot(epochs, validation_losses, marker="o", label="validation")
    loss_ax.set_ylabel("loss")
    loss_ax.legend()

    if validation_roc_aucs:
        roc_auc_ax = fig.add_subplot(grid[0, 1], sharex=loss_ax)
        roc_auc_ax.plot(
            range(1, len(validation_roc_aucs) + 1),
            validation_roc_aucs,
            marker="o",
            color="tab:orange",
        )
        roc_auc_ax.set_ylabel("validation pairwise ROC AUC")
        roc_auc_ax.set_xlabel("epoch")

    if learning_rates:
        lr_ax = fig.add_subplot(grid[1, 0], sharex=loss_ax)
        lr_ax.plot(range(1, len(learning_rates) + 1), learning_rates, color="tab:green")
        lr_ax.set_ylabel("learning rate")
        lr_ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        lr_ax.set_xlabel("epoch")
        loss_ax.tick_params(labelbottom=False)
    else:
        loss_ax.set_xlabel("epoch")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
