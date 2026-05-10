"""Command-line entry point for the Federated Attack Lab.

Usage:
    flal scenarios            # list shipped scenarios
    flal run <scenario>       # run scenario, print round-by-round metrics
    flal grad-leak            # demo: DLG on a single tiny gradient
"""
from __future__ import annotations
import argparse
import json
import sys
from typing import Optional

import torch

from .aggregators import (
    DPFedAvg, FedAvg, Krum, Median, NormClipping, TrimmedMean,
)
from .attacks import (
    GaussianNoiseAttack, InnerProductManipulation, LIEAttack,
    LabelFlipAttack, ScalingBackdoorAttack, SignFlipAttack,
    make_label_flipped_dataset,
)
from .client import ClientConfig, FLClient
from .data import (
    BackdoorConfig, inject_backdoor, make_synthetic_classification,
    partition_dirichlet_noniid, partition_iid,
)
from .gradient_leak import (
    DLGConfig, compute_gradient, deep_leakage_attack, defense_noise,
    defense_prune, defense_topk, psnr,
)
from .model import MLP
from .server import FLConfig, FLServer


SCENARIOS = {
    "baseline_iid": "10 IID clients, FedAvg, no attack",
    "single_byzantine_fedavg": "1/10 sends N(0,1) noise vs FedAvg (model collapses)",
    "single_byzantine_krum": "Same attack as above, defended by Krum",
    "backdoor_no_defense": "Bagdasaryan scaling backdoor vs FedAvg (high BD-acc)",
    "backdoor_norm_clip": "Same backdoor, defended by norm-clipping",
    "label_flip_dirichlet": "20% label-flip clients on non-IID partition",
}


def _build_clients(scenario: str, n_clients: int = 10):
    X, Y = make_synthetic_classification(n_total=2000, n_classes=10, n_features=20)
    if scenario == "label_flip_dirichlet":
        client_ds = partition_dirichlet_noniid(X[:1600], Y[:1600], n_clients, alpha=0.3)
    else:
        client_ds = partition_iid(X[:1600], Y[:1600], n_clients)
    test_ds = torch.utils.data.TensorDataset(X[1600:], Y[1600:])

    cfg = ClientConfig(local_epochs=1, batch_size=32, learning_rate=0.05, seed=0)
    backdoor_cfg = None
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]

    if scenario == "single_byzantine_fedavg" or scenario == "single_byzantine_krum":
        clients[0].attack = GaussianNoiseAttack(sigma=2.0)
    elif scenario == "backdoor_no_defense" or scenario == "backdoor_norm_clip":
        backdoor_cfg = BackdoorConfig(target_label=0)
        clients[0].dataset = inject_backdoor(clients[0].dataset, backdoor_cfg)
        clients[0].attack = ScalingBackdoorAttack(boost=10.0)
    elif scenario == "label_flip_dirichlet":
        for i in range(2):
            clients[i].dataset = make_label_flipped_dataset(clients[i].dataset, 7, 1)
            clients[i].attack = LabelFlipAttack()

    if scenario == "single_byzantine_krum":
        agg = Krum(num_byzantine=1)
    elif scenario == "backdoor_norm_clip":
        agg = NormClipping(clip=0.5)
    else:
        agg = FedAvg()
    return clients, agg, test_ds, backdoor_cfg


def cmd_scenarios(_args) -> int:
    print("Available scenarios:\n")
    for name, desc in SCENARIOS.items():
        print(f"  {name:32s} {desc}")
    return 0


def cmd_run(args) -> int:
    if args.scenario not in SCENARIOS:
        print(f"unknown scenario {args.scenario!r}", file=sys.stderr)
        return 2
    clients, agg, test_ds, bd_cfg = _build_clients(args.scenario)
    model = MLP(in_features=20, hidden=64, n_classes=10)
    server = FLServer(model, clients, agg,
                      FLConfig(num_rounds=args.rounds), test_ds, bd_cfg)
    history = server.run()
    out = []
    for m in history:
        rec = {"round": m.round, "test_acc": round(m.test_acc, 3),
               "test_loss": round(m.test_loss, 3),
               "server_norm": round(m.server_norm, 3)}
        if m.backdoor_acc is not None:
            rec["backdoor_acc"] = round(m.backdoor_acc, 3)
        out.append(rec)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for rec in out:
            print(rec)
    return 0


def cmd_grad_leak(args) -> int:
    torch.manual_seed(0)
    model = MLP(in_features=20, hidden=32, n_classes=10)
    x_true = torch.randn(1, 20)
    y_true = torch.tensor([3])
    grads = compute_gradient(model, x_true, y_true)
    if args.defense == "noise":
        grads = defense_noise(grads, sigma=args.defense_strength)
    elif args.defense == "prune":
        grads = defense_prune(grads, prune_ratio=args.defense_strength)
    elif args.defense == "topk":
        grads = defense_topk(grads, k_ratio=args.defense_strength)
    x_hat, y_hat, info = deep_leakage_attack(
        model, grads, x_shape=(1, 20), n_classes=10,
        config=DLGConfig(iters=args.iters, lr=args.lr, use_idlg=True),
    )
    print(json.dumps({
        "true_label": int(y_true.item()),
        "recovered_label": y_hat,
        "psnr_db": round(psnr(x_true, x_hat), 2),
        "iters": info["iters"],
        "final_loss": info["final_loss"],
        "defense": args.defense,
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="flal",
                                 description="Federated Learning Attack Lab")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("scenarios", help="list scenarios").set_defaults(func=cmd_scenarios)

    pr = sub.add_parser("run", help="run a scenario")
    pr.add_argument("scenario")
    pr.add_argument("--rounds", type=int, default=15)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_run)

    pg = sub.add_parser("grad-leak", help="DLG demo")
    pg.add_argument("--iters", type=int, default=200)
    pg.add_argument("--lr", type=float, default=0.1)
    pg.add_argument("--defense", choices=["none", "noise", "prune", "topk"],
                    default="none")
    pg.add_argument("--defense-strength", type=float, default=0.01)
    pg.set_defaults(func=cmd_grad_leak)
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if not hasattr(args, "func"):
        build_parser().print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
