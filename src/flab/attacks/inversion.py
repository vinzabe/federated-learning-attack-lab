"""Gradient inversion — reconstruct a client's private input from its update.

For logistic regression the per-example gradient is

    grad = (sigmoid(w . x) - y) * x

i.e. a SCALAR multiple of the input x. So a single-example update points exactly
along x: the server (or anyone who sees the individual update — which robust
aggregation requires) recovers the input DIRECTION exactly, no optimisation needed.

Leakage is scored as |cosine(recovered_direction, true_x)| in [0, 1]:
  1.0 = the input is fully revealed (up to scale/sign), 0.0 = nothing recovered.

Batching is the honest nuance: a B-example update is a weighted SUM of B such
vectors, so a single input's direction is diluted as B grows. Small local batches —
common in cross-device FL — leak the most.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def reconstruct_direction(grad: Array) -> Array:
    """Recover the unit direction of the input(s) that produced this gradient."""
    norm = float(np.linalg.norm(grad))
    if norm == 0:
        return np.zeros_like(grad)
    return grad / norm


def leakage(grad: Array, true_x: Array) -> float:
    """|cosine| between the reconstructed direction and the true input. 1 = full leak."""
    rec = reconstruct_direction(grad)
    tx = true_x / np.linalg.norm(true_x) if np.linalg.norm(true_x) > 0 else true_x
    if np.linalg.norm(rec) == 0 or np.linalg.norm(tx) == 0:
        return 0.0
    return float(abs(np.dot(rec, tx)))
