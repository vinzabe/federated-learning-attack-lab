"""Command-line interface.

    flab matrix       threat-by-defense matrix: the headline blind spots
    flab matrix --json
    flab decompose    show that DP's clip defends poisoning and its noise defends
                      privacy — two mechanisms people conflate
    flab leak         gradient inversion vs local batch size
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence

import numpy as np

from .attacks.inversion import leakage
from .data import make_federation
from .defense.aggregation import NAMED
from .defense.dp import DPConfig
from .lab import Defense, defense_matrix, poisoning_accuracy, privacy_leakage
from .model import gradient


def _matrix(as_json: bool) -> int:
    rows = defense_matrix()
    if as_json:
        print(json.dumps([dataclasses.asdict(r) for r in rows], indent=2))
        return 0
    print(f"{'defense':<18}{'clean':>7}{'poisoned':>10}{'leakage':>9}")
    print("-" * 44)
    for r in rows:
        print(f"{r.defense:<18}{r.clean_accuracy:>7.2f}"
              f"{r.poisoned_accuracy:>10.2f}{r.privacy_leakage:>9.2f}")
    print("\nRobust aggregation (median/krum): poison defended, leakage still 1.00 —")
    print("it must inspect each client's update, so it buys ZERO privacy.")
    print("DP: leakage falls, at a utility cost. Defending both -> pay both (last row).")
    return 0


def _decompose() -> int:
    fed = make_federation(seed=0)
    configs = [
        ("clip-only  (C=0.5, sigma=0)", DPConfig(clip=0.5, sigma=0.0)),
        ("noise-only (C=50,  sigma=4)", DPConfig(clip=50.0, sigma=4.0)),
        ("clip+noise (C=0.5, sigma=4)", DPConfig(clip=0.5, sigma=4.0)),
    ]
    print(f"{'DP configuration':<28}{'poisoned':>10}{'leakage':>9}")
    print("-" * 47)
    for name, cfg in configs:
        d = Defense("dp", NAMED["mean"], cfg, dp_on=True)
        print(f"{name:<28}{poisoning_accuracy(fed, d, seed=0):>10.2f}"
              f"{privacy_leakage(fed, d, seed=0):>9.2f}")
    print("\nThe CLIP defends poisoning (clip-only keeps accuracy high, no privacy).")
    print("The NOISE defends privacy (noise-only leakage ~0, but poison returns).")
    print("They are two mechanisms bundled as 'DP'; tune them as if they were one")
    print("and you reopen the poisoning door while the privacy number still looks fine.")
    return 0


def _mean_leakage(batch: int, trials: int = 300, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    dim = 6
    w = rng.standard_normal(dim)
    vals = []
    for _ in range(trials):
        x = rng.standard_normal((batch, dim))
        y = (rng.uniform(size=batch) < 0.5).astype(np.float64)
        vals.append(leakage(gradient(w, x, y), x[0]))
    return float(np.mean(vals))


def _leak() -> int:
    print(f"{'local batch size':<18}{'mean inversion leakage':>24}")
    print("-" * 42)
    for batch in (1, 2, 4, 8, 16):
        print(f"{batch:<18}{_mean_leakage(batch):>24.2f}")
    print("\nA single-example update points exactly along its input (leakage 1.0).")
    print("Larger local batches dilute it (mean over 300 draws) — but small batches")
    print("are common in FL, and robust aggregation forces per-client visibility anyway.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="flab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("matrix", help="threat-by-defense matrix")
    m.add_argument("--json", action="store_true")
    sub.add_parser("decompose", help="DP clip vs noise decomposition")
    sub.add_parser("leak", help="gradient inversion vs batch size")
    args = p.parse_args(argv)
    if args.cmd == "matrix":
        return _matrix(args.json)
    if args.cmd == "decompose":
        return _decompose()
    if args.cmd == "leak":
        return _leak()
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
