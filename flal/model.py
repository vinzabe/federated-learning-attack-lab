"""
Small models for FL experiments — kept tiny so attacks/defenses can be
benchmarked CPU-only in seconds.
"""
from __future__ import annotations
from typing import Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_features: int = 20, hidden: int = 64, n_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class TinyConv(nn.Module):
    """Tiny CNN for image-like inputs (1x8x8 by default)."""
    def __init__(self, n_classes: int = 10, in_channels: int = 1, in_hw: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.fc = nn.Linear(16 * (in_hw // 2) * (in_hw // 2), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        return self.fc(x)


# --- parameter <-> flat-vector helpers (used by aggregators + gradient leak)

def params_to_vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def vector_to_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset:offset + n].view_as(p))
            offset += n


def state_dict_to_vector(state_dict: dict) -> torch.Tensor:
    return torch.cat([t.detach().reshape(-1) for t in state_dict.values()])


def vector_to_state_dict(template: dict, vec: torch.Tensor) -> dict:
    out = {}
    offset = 0
    for k, t in template.items():
        n = t.numel()
        out[k] = vec[offset:offset + n].view_as(t).clone()
        offset += n
    return out
