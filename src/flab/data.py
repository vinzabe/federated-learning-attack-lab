"""Synthetic federated dataset: a linearly-separable-ish binary task split across
clients. Seeded so every experiment reproduces exactly.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True, slots=True)
class Client:
    id: int
    x: Array  # (n_i, d)
    y: Array  # (n_i,) in {0,1}


@dataclasses.dataclass(frozen=True, slots=True)
class Federation:
    clients: tuple[Client, ...]
    dim: int

    def all_x(self) -> Array:
        return np.vstack([c.x for c in self.clients])

    def all_y(self) -> Array:
        return np.concatenate([c.y for c in self.clients])


def make_federation(
    n_clients: int = 8, per_client: int = 16, dim: int = 6, seed: int = 0
) -> Federation:
    rng = np.random.default_rng(seed)
    w_true = rng.standard_normal(dim) * 2.5  # sharpen separability -> strong clean model
    clients = []
    for cid in range(n_clients):
        x = rng.standard_normal((per_client, dim))
        logits = x @ w_true
        # a little label noise so the task isn't trivially separable
        p = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.uniform(size=per_client) < p).astype(np.float64)
        clients.append(Client(cid, x, y))
    return Federation(tuple(clients), dim)
