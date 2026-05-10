"""
Federated learning poisoning attacks.

Implemented:
  - GaussianNoiseAttack    : pure Byzantine — sends N(0, sigma^2 I) updates.
  - SignFlipAttack         : negates the honest gradient (untargeted).
  - LabelFlipAttack        : trains on flipped-label data (untargeted, data poisoning).
  - ScalingBackdoorAttack  : Bagdasaryan et al. 2020 — train with backdoor data,
                              then scale the resulting delta by `boost`.
  - InnerProductManipulation: chooses a delta whose inner product w/ honest
                              average maximises a target direction (used to
                              evade norm-bounded defenses; Baruch et al. 2019).
  - LIE (Little Is Enough) : Baruch, Baruch & Goldberg 2019 — perturbation
                              within sigma * std of honest mean that survives
                              robust aggregators.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from .data import BackdoorConfig, inject_backdoor


class BaseAttack:
    """All attacks subclass this. Returns the *delta* to send to server."""
    name = "base"
    def __init__(self, active_after_round: int = 0):
        self.active_after_round = active_after_round
        self._round = 0

    def is_active(self) -> bool:
        return self._round >= self.active_after_round

    def step(self) -> None:
        self._round += 1

    def craft_update(self, *, client_id: int, global_vec: torch.Tensor,
                     honest_delta: torch.Tensor, local_model: nn.Module,
                     dataset: Dataset) -> torch.Tensor:
        raise NotImplementedError


class GaussianNoiseAttack(BaseAttack):
    name = "gaussian_noise"
    def __init__(self, sigma: float = 1.0, **kw):
        super().__init__(**kw)
        self.sigma = sigma

    def craft_update(self, *, honest_delta, **kw):
        if not self.is_active():
            return honest_delta
        return torch.randn_like(honest_delta) * self.sigma


class SignFlipAttack(BaseAttack):
    name = "sign_flip"
    def __init__(self, scale: float = 1.0, **kw):
        super().__init__(**kw)
        self.scale = scale

    def craft_update(self, *, honest_delta, **kw):
        if not self.is_active():
            return honest_delta
        return -self.scale * honest_delta


class LabelFlipAttack(BaseAttack):
    """Data-poisoning: the honest_delta was already trained on flipped labels."""
    name = "label_flip"
    def __init__(self, **kw):
        super().__init__(**kw)

    def craft_update(self, *, honest_delta, **kw):
        return honest_delta


def make_label_flipped_dataset(dataset: Dataset, source_label: int,
                               target_label: int) -> Dataset:
    """Helper used to build a poisoned client dataset (e.g. all 7s -> 1s)."""
    from torch.utils.data import TensorDataset
    X = dataset.tensors[0].clone()
    Y = dataset.tensors[1].clone()
    Y[Y == source_label] = target_label
    return TensorDataset(X, Y)


class ScalingBackdoorAttack(BaseAttack):
    """
    Trains a backdoored update locally, then scales it by `boost` so the
    backdoor survives FedAvg dilution. boost ~= n_clients / n_malicious is
    classic from Bagdasaryan et al.
    """
    name = "scaling_backdoor"
    def __init__(self, boost: float = 10.0, **kw):
        super().__init__(**kw)
        self.boost = boost

    def craft_update(self, *, honest_delta, **kw):
        if not self.is_active():
            return honest_delta
        return self.boost * honest_delta


class InnerProductManipulation(BaseAttack):
    """
    Sends -boost * honest_delta clipped to a norm budget — useful against
    NormClipping (it stays within budget but pushes the model away from
    progress).
    """
    name = "ipm"
    def __init__(self, boost: float = 5.0, norm_budget: Optional[float] = None, **kw):
        super().__init__(**kw)
        self.boost = boost
        self.norm_budget = norm_budget

    def craft_update(self, *, honest_delta, **kw):
        if not self.is_active():
            return honest_delta
        v = -self.boost * honest_delta
        if self.norm_budget is not None:
            n = v.norm()
            if n > self.norm_budget:
                v = v * (self.norm_budget / (n + 1e-12))
        return v


class LIEAttack(BaseAttack):
    """
    "Little Is Enough" (Baruch et al. 2019). Crafts mu - z * sigma where
    mu, sigma are estimated from the malicious group's own (honest) deltas.
    Approximation here: uses honest_delta as estimate of mu and a constant
    `coord_std` as sigma (the lab harness collects honest deltas first).
    """
    name = "lie"
    def __init__(self, z: float = 0.5, coord_std: float = 0.05, **kw):
        super().__init__(**kw)
        self.z = z
        self.coord_std = coord_std

    def craft_update(self, *, honest_delta, **kw):
        if not self.is_active():
            return honest_delta
        return honest_delta - self.z * self.coord_std * torch.ones_like(honest_delta)


def make_backdoor_client_dataset(clean: Dataset, cfg: BackdoorConfig,
                                 seed: int = 0) -> Dataset:
    return inject_backdoor(clean, cfg, seed=seed)
