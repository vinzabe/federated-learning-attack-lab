"""Differential-privacy-flavoured defense: clip each client update, add Gaussian
noise. This is the standard defense against gradient LEAKAGE.

Note the asymmetry the lab exposes: clipping also bounds a malicious client's
magnitude (a little poison-robustness for free), but the noise that actually hides
the data is blind to a within-clip sign-flip and, turned up far enough to matter for
poisoning, destroys the model.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True, slots=True)
class DPConfig:
    clip: float = 1.0
    sigma: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.clip <= 0:
            raise ValueError("clip must be > 0")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")


def clip_grad(grad: Array, clip: float) -> Array:
    norm = float(np.linalg.norm(grad))
    return grad * (clip / norm) if norm > clip else grad


def privatize(grad: Array, cfg: DPConfig, rng: np.random.Generator) -> Array:
    """Clip to the L2 bound, then add isotropic Gaussian noise scaled to the bound."""
    clipped = clip_grad(grad, cfg.clip)
    if cfg.sigma == 0:
        return clipped
    noise = rng.standard_normal(grad.shape) * (cfg.sigma * cfg.clip)
    return np.asarray(clipped + noise, dtype=np.float64)
