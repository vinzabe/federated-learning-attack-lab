"""
Local client trainer — performs `local_epochs` of SGD on the client's
private data, returns the *delta* (new_params - global_params) suitable
for any aggregator (FedAvg, Krum, Median, TrimmedMean).

A client also carries an `attack` object that may inspect / mutate the
delta before it is reported. This is the core hook every poisoning
attack uses.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .model import params_to_vector, vector_to_params


@dataclass
class ClientConfig:
    local_epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 0.05
    weight_decay: float = 0.0
    seed: int = 0


def _fresh_loader(dataset: Dataset, batch_size: int, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=g)


class FLClient:
    """A federated learning client. May be benign or malicious."""
    def __init__(self, client_id: int, dataset: Dataset, config: ClientConfig,
                 attack: Optional["BaseAttack"] = None):
        self.client_id = client_id
        self.dataset = dataset
        self.config = config
        self.attack = attack  # None == benign

    def is_malicious(self) -> bool:
        return self.attack is not None and self.attack.is_active()

    def train_round(self, global_model: nn.Module,
                    loss_fn=None) -> torch.Tensor:
        """Returns delta = new_params - global_params (flat tensor)."""
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()

        global_vec = params_to_vector(global_model).clone()
        local_model = type(global_model)(*self._infer_init_args(global_model))
        local_model.load_state_dict(global_model.state_dict())

        optimizer = torch.optim.SGD(
            local_model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loader = _fresh_loader(self.dataset, self.config.batch_size, self.config.seed)
        local_model.train()
        for _ in range(self.config.local_epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = local_model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()

        new_vec = params_to_vector(local_model)
        delta = new_vec - global_vec

        if self.attack is not None:
            delta = self.attack.craft_update(
                client_id=self.client_id,
                global_vec=global_vec,
                honest_delta=delta,
                local_model=local_model,
                dataset=self.dataset,
            )
        return delta.detach()

    @staticmethod
    def _infer_init_args(model: nn.Module):
        # Inspect first/last layer to rebuild model with same shape.
        from .model import MLP, TinyConv
        if isinstance(model, MLP):
            return (model.fc1.in_features, model.fc1.out_features, model.fc3.out_features)
        if isinstance(model, TinyConv):
            in_ch = model.conv1.in_channels
            n_classes = model.fc.out_features
            # infer in_hw from fc.in_features = 16 * (in_hw//2)^2
            half = int((model.fc.in_features // 16) ** 0.5)
            return (n_classes, in_ch, half * 2)
        return ()
