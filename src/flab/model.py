"""Logistic regression and the per-client gradient that federated learning shares.

Deliberately the simplest useful model, because it is exactly the setting where the
"gradients are safe to share" intuition is most confidently stated — and most wrong.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def sigmoid(z: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def predict_proba(w: Array, x: Array) -> Array:
    return sigmoid(x @ w)


def accuracy(w: Array, x: Array, y: Array) -> float:
    return float(np.mean((predict_proba(w, x) >= 0.5).astype(np.float64) == y))


def gradient(w: Array, x: Array, y: Array) -> Array:
    """Mean cross-entropy gradient w.r.t. w over the batch (x, y)."""
    err = predict_proba(w, x) - y          # (n,)
    return np.asarray((x.T @ err) / x.shape[0], dtype=np.float64)  # (d,)


def sgd_step(w: Array, grad: Array, lr: float) -> Array:
    return w - lr * grad
