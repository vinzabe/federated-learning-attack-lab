"""
Federated server orchestrator. Drives multiple rounds of:

  for round r:
      sample clients
      each client trains locally and returns a delta
      aggregator combines deltas into a server update
      server applies update; logs metrics

The server is implementation-agnostic to attack/defense.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import math
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .aggregators import AggregationResult, BaseAggregator, FedAvg
from .client import FLClient
from .data import BackdoorConfig, add_trigger_to_inputs
from .model import params_to_vector, vector_to_params


@dataclass
class RoundMetrics:
    round: int
    selected_clients: List[int]
    test_loss: float
    test_acc: float
    backdoor_acc: Optional[float] = None
    update_norms: List[float] = field(default_factory=list)
    server_norm: float = 0.0
    info: dict = field(default_factory=dict)


@dataclass
class FLConfig:
    num_rounds: int = 10
    clients_per_round: Optional[int] = None  # None = all
    server_lr: float = 1.0
    seed: int = 0


def _eval(model: nn.Module, ds: Dataset, batch_size: int = 256) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(ds), batch_size):
            xb = ds.tensors[0][i:i + batch_size]
            yb = ds.tensors[1][i:i + batch_size]
            logits = model(xb)
            total_loss += float(loss_fn(logits, yb))
            total_correct += int((logits.argmax(-1) == yb).sum())
            total += len(yb)
    return total_loss / max(1, total), total_correct / max(1, total)


def _backdoor_eval(model: nn.Module, ds: Dataset, cfg: BackdoorConfig,
                   batch_size: int = 256) -> float:
    """Fraction of triggered (non-target-class) inputs predicted as target."""
    model.eval()
    X = ds.tensors[0]
    Y = ds.tensors[1]
    mask = Y != cfg.target_label
    X_eval = add_trigger_to_inputs(X[mask], cfg)
    if len(X_eval) == 0:
        return 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(X_eval), batch_size):
            xb = X_eval[i:i + batch_size]
            logits = model(xb)
            preds = logits.argmax(-1)
            correct += int((preds == cfg.target_label).sum())
            total += len(xb)
    return correct / max(1, total)


class FLServer:
    def __init__(self, global_model: nn.Module, clients: List[FLClient],
                 aggregator: BaseAggregator, config: FLConfig,
                 test_dataset: Optional[Dataset] = None,
                 backdoor_cfg: Optional[BackdoorConfig] = None):
        self.model = global_model
        self.clients = clients
        self.aggregator = aggregator
        self.config = config
        self.test_dataset = test_dataset
        self.backdoor_cfg = backdoor_cfg
        self.history: List[RoundMetrics] = []
        self._rng = random.Random(config.seed)

    def _sample_clients(self) -> List[FLClient]:
        n = self.config.clients_per_round or len(self.clients)
        n = min(n, len(self.clients))
        return self._rng.sample(self.clients, n)

    def run(self) -> List[RoundMetrics]:
        for r in range(self.config.num_rounds):
            selected = self._sample_clients()
            deltas = []
            ids = []
            for c in selected:
                delta = c.train_round(self.model)
                deltas.append(delta)
                ids.append(c.client_id)
                if c.attack is not None:
                    c.attack.step()

            agg_result = self.aggregator.aggregate(deltas, ids)
            global_vec = params_to_vector(self.model)
            new_vec = global_vec + self.config.server_lr * agg_result.aggregate
            vector_to_params(self.model, new_vec)

            test_loss, test_acc = (float("nan"), float("nan"))
            if self.test_dataset is not None:
                test_loss, test_acc = _eval(self.model, self.test_dataset)
            bd_acc = None
            if self.test_dataset is not None and self.backdoor_cfg is not None:
                bd_acc = _backdoor_eval(self.model, self.test_dataset, self.backdoor_cfg)

            metrics = RoundMetrics(
                round=r,
                selected_clients=ids,
                test_loss=test_loss,
                test_acc=test_acc,
                backdoor_acc=bd_acc,
                update_norms=[float(d.norm()) for d in deltas],
                server_norm=float(agg_result.aggregate.norm()),
                info=dict(agg_result.info or {}),
            )
            self.history.append(metrics)
        return self.history
