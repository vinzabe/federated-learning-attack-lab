"""
Synthetic federated datasets — IID and pathological non-IID partitions.

For reproducibility we generate datasets in-memory rather than relying on
torchvision/datasets. The synthetic problem is a 2D / 10D Gaussian
mixture classification task that is small enough to train CPU-only in
seconds yet rich enough to exhibit the full landscape of FL attacks.

Includes:
  - IID partitioner
  - Dirichlet non-IID partitioner (alpha controls heterogeneity)
  - Backdoor injector (Bagdasaryan et al. 2020) — adds a trigger pattern
    on a malicious client's data and remaps to a target label
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset


def make_synthetic_classification(
    n_total: int = 2000,
    n_classes: int = 10,
    n_features: int = 20,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gaussian mixture: each class has its own mean + isotropic covariance."""
    rng = np.random.RandomState(seed)
    means = rng.randn(n_classes, n_features) * 3.0
    samples_per_class = n_total // n_classes
    Xs, Ys = [], []
    for c in range(n_classes):
        Xs.append(rng.randn(samples_per_class, n_features) + means[c])
        Ys.append(np.full(samples_per_class, c))
    X = np.concatenate(Xs)
    Y = np.concatenate(Ys)
    perm = rng.permutation(len(X))
    X, Y = X[perm], Y[perm]
    return torch.from_numpy(X.astype(np.float32)), torch.from_numpy(Y.astype(np.int64))


def partition_iid(X: torch.Tensor, Y: torch.Tensor, n_clients: int,
                  seed: int = 0) -> List[TensorDataset]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X))
    chunks = np.array_split(perm, n_clients)
    return [TensorDataset(X[i], Y[i]) for i in chunks]


def partition_dirichlet_noniid(X: torch.Tensor, Y: torch.Tensor, n_clients: int,
                               alpha: float = 0.5, seed: int = 0) -> List[TensorDataset]:
    """
    Dirichlet-distributed non-IID partitioning (Hsu et al. 2019).
    alpha -> 0 = extremely unbalanced (each client gets only 1-2 classes)
    alpha -> inf = nearly IID
    """
    rng = np.random.RandomState(seed)
    classes = sorted(int(c) for c in torch.unique(Y).tolist())
    client_indices: List[List[int]] = [[] for _ in range(n_clients)]
    for c in classes:
        idx = (Y == c).nonzero(as_tuple=True)[0].tolist()
        rng.shuffle(idx)
        proportions = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(proportions) * len(idx)).astype(int)
        prev = 0
        for ci, cut in enumerate(cuts):
            client_indices[ci].extend(idx[prev:cut])
            prev = cut
    out = []
    for inds in client_indices:
        if not inds:
            inds = [0]
        out.append(TensorDataset(X[inds], Y[inds]))
    return out


@dataclass
class BackdoorConfig:
    target_label: int = 0
    trigger_dims: List[int] = field(default_factory=lambda: [0, 1, 2])
    trigger_value: float = 5.0
    poison_fraction: float = 1.0  # fraction of malicious client's data poisoned


def inject_backdoor(dataset: TensorDataset, config: BackdoorConfig,
                    seed: int = 0) -> TensorDataset:
    """Add a static feature trigger + remap label."""
    rng = np.random.RandomState(seed)
    X = dataset.tensors[0].clone()
    Y = dataset.tensors[1].clone()
    n_poison = int(len(X) * config.poison_fraction)
    idx = rng.choice(len(X), size=n_poison, replace=False)
    for d in config.trigger_dims:
        X[idx, d] = config.trigger_value
    Y[idx] = config.target_label
    return TensorDataset(X, Y)


def add_trigger_to_inputs(X: torch.Tensor, config: BackdoorConfig) -> torch.Tensor:
    """Add the trigger to held-out inputs for backdoor evaluation."""
    out = X.clone()
    for d in config.trigger_dims:
        out[:, d] = config.trigger_value
    return out
