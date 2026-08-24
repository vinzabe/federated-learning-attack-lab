"""Model-poisoning attack: a malicious client sends a boosted, reversed update to
drag the global model away from the objective.

    grad_malicious = -boost * honest_reference_gradient

With plain averaging over n clients, boost >= n lets the single attacker dominate the
mean. Robust aggregation is designed to reject exactly this kind of outlier; the lab
measures whether each aggregator actually does.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def sign_flip(reference_grad: Array, boost: float = 8.0) -> Array:
    """Return a poisoned update that points opposite the honest direction, scaled."""
    if boost < 0:
        raise ValueError("boost must be >= 0")
    return np.asarray(-boost * reference_grad, dtype=np.float64)
