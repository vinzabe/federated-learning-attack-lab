"""Robust aggregation rules — the standard defense against model poisoning.

Every rule here takes the LIST of individual client updates and combines them. That
is the crucial, load-bearing fact for this lab: to be robust, the server must SEE
each client's raw update. Robust aggregation is therefore fundamentally incompatible
with hiding individual updates — which is why it provides no privacy against gradient
inversion (see attacks/inversion.py).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Aggregator = Callable[[Array], Array]  # (n_clients, d) -> (d,)


def mean() -> Aggregator:
    def agg(grads: Array) -> Array:
        return np.asarray(grads.mean(axis=0), dtype=np.float64)
    return agg


def coordinate_median() -> Aggregator:
    def agg(grads: Array) -> Array:
        return np.asarray(np.median(grads, axis=0), dtype=np.float64)
    return agg


def trimmed_mean(trim: int = 1) -> Aggregator:
    """Drop the `trim` highest and lowest values per coordinate, then average."""
    def agg(grads: Array) -> Array:
        n = grads.shape[0]
        if 2 * trim >= n:
            return np.asarray(np.median(grads, axis=0), dtype=np.float64)
        s = np.sort(grads, axis=0)
        return np.asarray(s[trim:n - trim].mean(axis=0), dtype=np.float64)
    return agg


def krum(n_malicious: int = 1) -> Aggregator:
    """Krum: pick the single update whose distance to its n-f-2 nearest neighbours is
    smallest. A poisoned update, being far from the honest cluster, is not selected."""
    def agg(grads: Array) -> Array:
        n = grads.shape[0]
        k = n - n_malicious - 2
        if k < 1:  # too few clients for Krum's guarantee; fall back to median
            return np.asarray(np.median(grads, axis=0), dtype=np.float64)
        scores = []
        for i in range(n):
            d = np.sum((grads - grads[i]) ** 2, axis=1)
            nearest = np.sort(d)[1:k + 1]  # exclude self (distance 0)
            scores.append(float(np.sum(nearest)))
        return np.asarray(grads[int(np.argmin(scores))], dtype=np.float64)
    return agg


NAMED: dict[str, Aggregator] = {
    "mean": mean(),
    "median": coordinate_median(),
    "trimmed_mean": trimmed_mean(1),
    "krum": krum(1),
}
