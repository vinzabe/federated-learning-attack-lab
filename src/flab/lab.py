"""Orchestration: run federated training under attack + defense, and build the
threat-by-defense matrix that is this project's point.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

from .attacks.inversion import leakage
from .attacks.poison import sign_flip
from .data import Federation, make_federation
from .defense.aggregation import NAMED, Aggregator
from .defense.dp import DPConfig, privatize
from .model import accuracy, gradient, sgd_step

Array = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True, slots=True)
class Defense:
    name: str
    aggregator: Aggregator
    dp: DPConfig
    dp_on: bool  # whether client updates are privatized before the server sees them


def _client_update(
    w: Array, cx: Array, cy: Array, defense: Defense, rng: np.random.Generator
) -> Array:
    g = gradient(w, cx, cy)
    return privatize(g, defense.dp, rng) if defense.dp_on else g


def train(
    fed: Federation,
    defense: Defense,
    *,
    malicious_id: int | None,
    boost: float = 8.0,
    rounds: int = 60,
    lr: float = 0.5,
    seed: int = 0,
) -> Array:
    """Run `rounds` of federated SGD; return the final global weights."""
    rng = np.random.default_rng(seed)
    w = np.zeros(fed.dim)
    for _ in range(rounds):
        updates = []
        for c in fed.clients:
            if c.id == malicious_id:
                honest = gradient(w, c.x, c.y)
                mal = sign_flip(honest, boost)
                updates.append(privatize(mal, defense.dp, rng)
                               if defense.dp_on else mal)
            else:
                updates.append(_client_update(w, c.x, c.y, defense, rng))
        agg = defense.aggregator(np.vstack(updates))
        w = sgd_step(w, agg, lr)
    return w


def poisoning_accuracy(fed: Federation, defense: Defense, **kw: object) -> float:
    """Test accuracy of the global model when client 0 is malicious."""
    w = train(fed, defense, malicious_id=0, **kw)  # type: ignore[arg-type]
    return accuracy(w, fed.all_x(), fed.all_y())


def privacy_leakage(fed: Federation, defense: Defense, seed: int = 0) -> float:
    """Leakage of an HONEST client's single-example update, as the server sees it.

    Robust aggregation requires the server to see this individual update, so the
    aggregator is irrelevant here — only whether DP was applied changes the number.
    That is precisely why 'robust but no DP' leaks fully.
    """
    rng = np.random.default_rng(seed)
    honest = fed.clients[1]
    x1 = honest.x[:1]
    y1 = honest.y[:1]
    w = np.zeros(fed.dim)
    g = gradient(w, x1, y1)
    seen = privatize(g, defense.dp, rng) if defense.dp_on else g
    return leakage(seen, x1[0])


def standard_defenses() -> list[Defense]:
    strong_dp = DPConfig(clip=0.5, sigma=4.0, seed=0)
    return [
        Defense("none (mean)", NAMED["mean"], DPConfig(), dp_on=False),
        Defense("robust (median)", NAMED["median"], DPConfig(), dp_on=False),
        Defense("robust (krum)", NAMED["krum"], DPConfig(), dp_on=False),
        Defense("DP only", NAMED["mean"], strong_dp, dp_on=True),
        Defense("robust + DP", NAMED["median"], strong_dp, dp_on=True),
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class MatrixRow:
    defense: str
    clean_accuracy: float
    poisoned_accuracy: float
    privacy_leakage: float


def defense_matrix(seed: int = 0) -> list[MatrixRow]:
    fed = make_federation(seed=seed)
    rows = []
    for d in standard_defenses():
        clean_w = train(fed, d, malicious_id=None, seed=seed)
        rows.append(MatrixRow(
            defense=d.name,
            clean_accuracy=accuracy(clean_w, fed.all_x(), fed.all_y()),
            poisoned_accuracy=poisoning_accuracy(fed, d, seed=seed),
            privacy_leakage=privacy_leakage(fed, d, seed=seed),
        ))
    return rows
