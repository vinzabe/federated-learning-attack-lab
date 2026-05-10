"""
Deep Leakage from Gradients (Zhu, Liu & Han, NeurIPS 2019) and the
improved iDLG (Zhao et al. 2020).

Given a single client's gradient on a batch of size 1, we can iteratively
recover the input x* and label y* by minimising

    || grad(loss(model(x), y), theta) - g_obs ||^2

with respect to (x, y). iDLG additionally observes that the sign of the
last-layer gradient row uniquely identifies the true label, so we can
analytically pin down y first, then optimise only x.

This module implements both, plus the standard defenses:
  - GradientNoiseDefense  : add Gaussian noise to g
  - GradientPruneDefense  : zero-out small magnitude entries
  - GradientCompressDefense: top-k sparsification

The eval metric is image-style PSNR on the recovered x.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gradient(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                     loss_fn=None) -> List[torch.Tensor]:
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    model.zero_grad()
    logits = model(x)
    loss = loss_fn(logits, y)
    grads = torch.autograd.grad(loss, list(model.parameters()),
                                 create_graph=False)
    return [g.detach().clone() for g in grads]


def infer_label_idlg(last_layer_grad: torch.Tensor) -> int:
    """
    iDLG label inference: for cross-entropy, the row of the last linear
    layer corresponding to the true class has negative sign sum.
    """
    # last_layer_grad: [n_classes, hidden] OR [n_classes]
    if last_layer_grad.dim() == 1:
        # bias term
        return int(last_layer_grad.argmin().item())
    row_sums = last_layer_grad.sum(dim=1)
    return int(row_sums.argmin().item())


@dataclass
class DLGConfig:
    iters: int = 200
    lr: float = 0.1
    use_idlg: bool = True
    seed: int = 0


def deep_leakage_attack(model: nn.Module, observed_grads: List[torch.Tensor],
                        x_shape: Tuple[int, ...], n_classes: int,
                        config: Optional[DLGConfig] = None) -> Tuple[torch.Tensor, int, dict]:
    """
    Returns recovered (x_hat, y_hat, info). Model must be in eval mode.
    """
    cfg = config or DLGConfig()
    g = torch.Generator()
    g.manual_seed(cfg.seed)

    model.eval()
    x_dummy = torch.randn(x_shape, generator=g, requires_grad=True)
    if cfg.use_idlg:
        y_hat = infer_label_idlg(observed_grads[-1])
        y_dummy = torch.tensor([y_hat], dtype=torch.long)
        params = [x_dummy]
    else:
        y_logits = torch.randn((x_shape[0], n_classes), generator=g, requires_grad=True)
        params = [x_dummy, y_logits]
        y_hat = -1

    optimizer = torch.optim.LBFGS(params, lr=cfg.lr, max_iter=20)
    losses = []
    loss_fn = nn.CrossEntropyLoss()

    def _closure():
        optimizer.zero_grad()
        if cfg.use_idlg:
            logits = model(x_dummy)
            loss = loss_fn(logits, y_dummy)
        else:
            logits = model(x_dummy)
            soft = F.softmax(y_logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = -(soft * log_probs).sum(dim=-1).mean()
        grads = torch.autograd.grad(loss, list(model.parameters()),
                                    create_graph=True)
        diff = sum(((gi - gj) ** 2).sum() for gi, gj in zip(grads, observed_grads))
        diff.backward()
        losses.append(float(diff.detach()))
        return diff

    for _ in range(cfg.iters):
        optimizer.step(_closure)
        if losses and losses[-1] < 1e-6:
            break

    if not cfg.use_idlg:
        y_hat = int(F.softmax(y_logits, dim=-1).argmax(dim=-1)[0].item())
    info = {"final_loss": losses[-1] if losses else float("nan"),
            "iters": len(losses)}
    return x_dummy.detach(), y_hat, info


def psnr(x_true: torch.Tensor, x_recovered: torch.Tensor,
         data_range: float = 1.0) -> float:
    mse = float(((x_true - x_recovered) ** 2).mean())
    if mse < 1e-12:
        return 100.0
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


# --- defenses ----------------------------------------------------------

def defense_noise(grads: List[torch.Tensor], sigma: float = 0.01,
                   seed: Optional[int] = None) -> List[torch.Tensor]:
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    return [t + torch.randn(t.shape, generator=g) * sigma for t in grads]


def defense_prune(grads: List[torch.Tensor], prune_ratio: float = 0.7) -> List[torch.Tensor]:
    out = []
    for t in grads:
        flat = t.flatten().abs()
        k = int(prune_ratio * flat.numel())
        if k == 0 or k >= flat.numel():
            out.append(t.clone())
            continue
        thresh = torch.kthvalue(flat, k).values
        mask = (t.abs() >= thresh).to(t.dtype)
        out.append(t * mask)
    return out


def defense_topk(grads: List[torch.Tensor], k_ratio: float = 0.1) -> List[torch.Tensor]:
    out = []
    for t in grads:
        flat = t.flatten()
        k = max(1, int(k_ratio * flat.numel()))
        absflat = flat.abs()
        thresh = torch.kthvalue(absflat, absflat.numel() - k + 1).values
        mask = (absflat >= thresh).to(t.dtype).view_as(t)
        out.append(t * mask)
    return out
