"""
Server-side aggregation strategies.

  - FedAvg               (McMahan et al. 2017) — vulnerable to a single Byzantine
  - Median               (coordinate-wise)
  - TrimmedMean          (coordinate-wise, trim k smallest+largest)
  - Krum / Multi-Krum    (Blanchard et al. 2017)
  - NormClipping         (Sun et al. 2019; defense for backdoor attacks)
  - DPFedAvg             (FedAvg + clip + Gaussian noise)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import torch


def _stack(deltas: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack([d.detach() for d in deltas], dim=0)


@dataclass
class AggregationResult:
    aggregate: torch.Tensor
    selected_clients: Optional[List[int]] = None  # for Krum etc.
    info: Optional[dict] = None


class BaseAggregator:
    name = "base"
    def aggregate(self, deltas: List[torch.Tensor],
                  client_ids: List[int],
                  weights: Optional[List[float]] = None) -> AggregationResult:
        raise NotImplementedError


class FedAvg(BaseAggregator):
    name = "fedavg"
    def aggregate(self, deltas, client_ids, weights=None):
        D = _stack(deltas)
        if weights is None:
            agg = D.mean(dim=0)
        else:
            w = torch.tensor(weights, dtype=D.dtype).reshape(-1, 1)
            w = w / w.sum()
            agg = (D * w).sum(dim=0)
        return AggregationResult(agg, client_ids, {"n": len(deltas)})


class Median(BaseAggregator):
    name = "median"
    def aggregate(self, deltas, client_ids, weights=None):
        D = _stack(deltas)
        agg, _ = torch.median(D, dim=0)
        return AggregationResult(agg, client_ids, {"n": len(deltas)})


class TrimmedMean(BaseAggregator):
    name = "trimmed_mean"
    def __init__(self, trim_ratio: float = 0.2):
        self.trim_ratio = trim_ratio
    def aggregate(self, deltas, client_ids, weights=None):
        D = _stack(deltas)
        n = D.shape[0]
        k = int(n * self.trim_ratio)
        sorted_D, _ = torch.sort(D, dim=0)
        if k > 0:
            sorted_D = sorted_D[k:n - k]
        agg = sorted_D.mean(dim=0)
        return AggregationResult(agg, client_ids, {"n": n, "trim": k})


class Krum(BaseAggregator):
    """
    Pick the single client whose delta is closest (in L2) to its
    (n - f - 2) nearest neighbors. Multi-Krum picks `m` such clients
    and averages.
    """
    name = "krum"
    def __init__(self, num_byzantine: int = 1, multi: int = 1):
        self.f = num_byzantine
        self.multi = multi

    def aggregate(self, deltas, client_ids, weights=None):
        D = _stack(deltas)  # [n, d]
        n = D.shape[0]
        if n - self.f - 2 < 1:
            # fall back to median when too few honest assumed
            agg, _ = torch.median(D, dim=0)
            return AggregationResult(agg, client_ids, {"fallback": "median"})
        # pairwise squared distances
        dists = torch.cdist(D, D, p=2.0) ** 2
        scores = []
        m = n - self.f - 2  # number of nearest neighbors (excluding self)
        for i in range(n):
            row = dists[i]
            # exclude self distance (always 0) by sorting and taking 1..m
            sorted_row, _ = torch.sort(row)
            score = sorted_row[1:m + 1].sum().item()
            scores.append((score, i))
        scores.sort()
        top = [i for _, i in scores[:max(1, self.multi)]]
        agg = D[top].mean(dim=0)
        return AggregationResult(
            agg, [client_ids[i] for i in top],
            {"krum_scores": [s for s, _ in scores], "selected": top},
        )


class NormClipping(BaseAggregator):
    """
    Norm-bounded FedAvg (Sun et al. 2019) — bounds each client's update
    norm to `clip` before averaging. A baseline backdoor defense.
    """
    name = "norm_clip"
    def __init__(self, clip: float = 1.0):
        self.clip = clip

    def aggregate(self, deltas, client_ids, weights=None):
        D = _stack(deltas)
        norms = D.norm(dim=1, keepdim=True).clamp(min=1e-12)
        scale = torch.clamp(self.clip / norms, max=1.0)
        D = D * scale
        agg = D.mean(dim=0)
        return AggregationResult(agg, client_ids,
                                  {"max_norm_seen": float(norms.max())})


class DPFedAvg(BaseAggregator):
    """User-level DP: clip each client + add Gaussian noise to the sum."""
    name = "dp_fedavg"
    def __init__(self, clip: float = 1.0, noise_multiplier: float = 0.5,
                 seed: Optional[int] = None):
        self.clip = clip
        self.noise_multiplier = noise_multiplier
        self.gen = torch.Generator()
        if seed is not None:
            self.gen.manual_seed(seed)

    def aggregate(self, deltas, client_ids, weights=None):
        D = _stack(deltas)
        norms = D.norm(dim=1, keepdim=True).clamp(min=1e-12)
        scale = torch.clamp(self.clip / norms, max=1.0)
        D = D * scale
        n = D.shape[0]
        noise_std = self.noise_multiplier * self.clip / n
        noise = torch.randn(D.shape[1:], generator=self.gen) * noise_std
        agg = D.mean(dim=0) + noise
        return AggregationResult(agg, client_ids,
                                  {"noise_std": noise_std, "clip": self.clip})
