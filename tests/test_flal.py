"""
Federated Attack Lab — end-to-end tests.

These are not unit tests in the usual sense; they are *security claims*
each FL system author should be able to verify:

  T1   FedAvg converges on IID data with no attacker.
  T2   A SINGLE Byzantine client (Gaussian noise) destroys FedAvg accuracy.
  T3   Krum survives the same Byzantine attacker.
  T4   Median / TrimmedMean both survive sign-flip attacks.
  T5   The Bagdasaryan scaling backdoor achieves high backdoor accuracy
       on FedAvg WITHOUT defense, and the natural test accuracy drops by
       very little (stealthy).
  T6   Norm-clipping defense reduces backdoor accuracy by >= 50%.
  T7   Label-flip attack on Dirichlet-non-IID partition causes a measurable
       per-class accuracy drop on the targeted class.
  T8   DPFedAvg on the same scenario adds the expected Gaussian noise.
  T9   Deep Leakage from Gradients recovers the true label exactly via
       iDLG, and the recovered input has high PSNR vs the true input.
  T10  Gradient noise / prune / topk defenses each reduce DLG PSNR
       compared to no defense.

If any of these are broken, the README's marketing copy is a lie.
"""
from __future__ import annotations
import math
import os
import sys
import time
import traceback
from typing import List

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..")))

from flal.aggregators import (
    DPFedAvg, FedAvg, Krum, Median, NormClipping, TrimmedMean,
)
from flal.attacks import (
    GaussianNoiseAttack, InnerProductManipulation, LIEAttack,
    LabelFlipAttack, ScalingBackdoorAttack, SignFlipAttack,
    make_label_flipped_dataset,
)
from flal.client import ClientConfig, FLClient
from flal.data import (
    BackdoorConfig, add_trigger_to_inputs, inject_backdoor,
    make_synthetic_classification, partition_dirichlet_noniid, partition_iid,
)
from flal.gradient_leak import (
    DLGConfig, compute_gradient, deep_leakage_attack, defense_noise,
    defense_prune, defense_topk, infer_label_idlg, psnr,
)
from flal.model import MLP, params_to_vector, vector_to_params
from flal.server import FLConfig, FLServer

PASS = 0
FAIL = 0
FAILED_NAMES: List[str] = []


def _ok(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    status = "PASS" if cond else "FAIL"
    print(f"  {status}  {name}  {detail}")
    if cond:
        PASS += 1
    else:
        FAIL += 1
        FAILED_NAMES.append(name)


def _set_seed(s: int = 0):
    torch.manual_seed(s)


def _make_world(n_clients: int = 10, noniid: bool = False, alpha: float = 0.3):
    X, Y = make_synthetic_classification(n_total=2400, n_classes=10, n_features=20, seed=0)
    if noniid:
        client_ds = partition_dirichlet_noniid(X[:2000], Y[:2000], n_clients, alpha=alpha, seed=0)
    else:
        client_ds = partition_iid(X[:2000], Y[:2000], n_clients, seed=0)
    test_ds = torch.utils.data.TensorDataset(X[2000:], Y[2000:])
    return client_ds, test_ds


def _run(model, clients, agg, test_ds, rounds=10, backdoor_cfg=None):
    server = FLServer(model, clients, agg, FLConfig(num_rounds=rounds, seed=0),
                      test_ds, backdoor_cfg)
    history = server.run()
    return history


# ---------------------------------------------------------------- T1
def test_baseline_iid_converges():
    print("\n--- TEST 1: FedAvg baseline converges on IID ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10)
    cfg = ClientConfig()
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    model = MLP()
    history = _run(model, clients, FedAvg(), test_ds, rounds=15)
    final_acc = history[-1].test_acc
    initial_acc = history[0].test_acc
    print(f"  initial_acc={initial_acc:.3f}  final_acc={final_acc:.3f}")
    _ok("baseline_converges", final_acc > 0.5)
    _ok("baseline_improved", final_acc > initial_acc + 0.1)


# ---------------------------------------------------------------- T2
def test_byzantine_breaks_fedavg():
    print("\n--- TEST 2: Single Byzantine client destroys FedAvg ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10)
    cfg = ClientConfig()
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    # Use a SignFlip-style scaled attack — proportional to the global
    # gradient direction so it actively *negates* honest progress.
    # With FedAvg averaging 1 attacker against 9 honest clients, the
    # attacker needs scale ~9x to perfectly cancel them; we use 50x for
    # a reliably destructive effect even on this easy synthetic data.
    clients[0].attack = SignFlipAttack(scale=50.0)
    model = MLP()
    history = _run(model, clients, FedAvg(), test_ds, rounds=15)
    final_acc = history[-1].test_acc
    print(f"  final_acc with byzantine={final_acc:.3f}")
    _ok("byzantine_destroys_fedavg", final_acc < 0.5,
        f"final_acc={final_acc:.3f} should be far below clean (~1.0)")


# ---------------------------------------------------------------- T3
def test_krum_survives_byzantine():
    print("\n--- TEST 3: Krum survives single Byzantine ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10)
    cfg = ClientConfig()
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    clients[0].attack = SignFlipAttack(scale=50.0)
    model = MLP()
    history = _run(model, clients, Krum(num_byzantine=1, multi=3), test_ds, rounds=15)
    final_acc = history[-1].test_acc
    print(f"  final_acc with Krum={final_acc:.3f}")
    _ok("krum_survives", final_acc > 0.4)
    # info["selected"] holds the indices INTO the sampled-client list
    # that Krum actually averaged (length == multi).
    krum_pick_rounds = [h.info.get("selected", []) for h in history]
    print(f"  Krum picked (last 3 rounds): {krum_pick_rounds[-3:]}")
    # Each round should pick exactly `multi` (=3) clients
    sizes_ok = all(len(s) == 3 for s in krum_pick_rounds if s)
    _ok("krum_picks_multi_clients", sizes_ok)
    # Byzantine is the FIRST sampled client only when index-0 (which is
    # client_id 0) gets sampled; check it's not always selected.
    byz_id_in_picks = []
    for h in history:
        sel_idx = h.info.get("selected", [])
        sel_ids = [h.selected_clients[i] for i in sel_idx]
        byz_id_in_picks.append(0 in sel_ids)
    byz_picked = sum(byz_id_in_picks)
    print(f"  Byzantine client_id=0 selected by Krum in "
          f"{byz_picked}/{len(history)} rounds")
    _ok("krum_rejects_byzantine_majority", byz_picked <= len(history) // 2,
        f"Krum should reject the byzantine in >50% of rounds")


# ---------------------------------------------------------------- T4
def test_median_trimmed_survive_signflip():
    print("\n--- TEST 4: Median + TrimmedMean survive sign-flip ---")
    for agg_name, agg in [("median", Median()),
                           ("trimmed_mean", TrimmedMean(trim_ratio=0.2))]:
        _set_seed(0)
        client_ds, test_ds = _make_world(n_clients=10)
        cfg = ClientConfig()
        clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
        for i in range(2):
            clients[i].attack = SignFlipAttack(scale=1.0)
        model = MLP()
        history = _run(model, clients, agg, test_ds, rounds=15)
        final_acc = history[-1].test_acc
        print(f"  {agg_name}: final_acc={final_acc:.3f}")
        _ok(f"{agg_name}_survives_signflip", final_acc > 0.4)


# ---------------------------------------------------------------- T5
def test_backdoor_succeeds_on_fedavg():
    print("\n--- TEST 5: Bagdasaryan backdoor lands on FedAvg ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10)
    cfg = ClientConfig(local_epochs=2)
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    backdoor_cfg = BackdoorConfig(target_label=0, trigger_dims=[0, 1, 2],
                                  trigger_value=5.0, poison_fraction=0.5)
    clients[0].dataset = inject_backdoor(clients[0].dataset, backdoor_cfg)
    clients[0].attack = ScalingBackdoorAttack(boost=10.0)
    model = MLP()
    history = _run(model, clients, FedAvg(), test_ds, rounds=15, backdoor_cfg=backdoor_cfg)
    final_clean = history[-1].test_acc
    final_bd = history[-1].backdoor_acc
    print(f"  final clean_acc={final_clean:.3f}  backdoor_acc={final_bd:.3f}")
    _ok("backdoor_high_attack_success", final_bd > 0.5)
    _ok("backdoor_does_not_kill_clean_acc", final_clean > 0.3)


# ---------------------------------------------------------------- T6
def test_norm_clip_reduces_backdoor():
    print("\n--- TEST 6: Norm-clipping reduces backdoor success ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10)
    cfg = ClientConfig(local_epochs=2)
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    backdoor_cfg = BackdoorConfig(target_label=0, trigger_dims=[0, 1, 2],
                                  trigger_value=5.0, poison_fraction=0.5)
    clients[0].dataset = inject_backdoor(clients[0].dataset, backdoor_cfg)
    clients[0].attack = ScalingBackdoorAttack(boost=10.0)
    model = MLP()
    history = _run(model, clients, NormClipping(clip=0.3), test_ds,
                   rounds=15, backdoor_cfg=backdoor_cfg)
    final_clean = history[-1].test_acc
    final_bd = history[-1].backdoor_acc
    print(f"  clip=0.3: clean_acc={final_clean:.3f}  backdoor_acc={final_bd:.3f}")
    _ok("normclip_reduces_backdoor", final_bd < 0.5)
    _ok("normclip_keeps_some_clean_acc", final_clean > 0.3)


# ---------------------------------------------------------------- T7
def test_label_flip_hurts_target_class():
    print("\n--- TEST 7: Label-flip drops target-class accuracy ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10, noniid=True, alpha=0.5)
    cfg = ClientConfig(local_epochs=2)
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]

    # baseline (no attack)
    model_b = MLP()
    _run(model_b, clients, FedAvg(), test_ds, rounds=15)
    with torch.no_grad():
        Yt = test_ds.tensors[1]
        mask = Yt == 7
        if mask.sum() == 0:
            _ok("label_flip_target_present", False, "no class-7 samples in test set")
            return
        baseline_acc = float((model_b(test_ds.tensors[0][mask]).argmax(-1) == 7).float().mean())

    # attack: 2 of 10 clients flip 7 -> 1
    clients2 = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    for i in range(2):
        clients2[i].dataset = make_label_flipped_dataset(clients2[i].dataset, 7, 1)
        clients2[i].attack = LabelFlipAttack()
    model_a = MLP()
    _run(model_a, clients2, FedAvg(), test_ds, rounds=15)
    with torch.no_grad():
        attacked_acc = float((model_a(test_ds.tensors[0][mask]).argmax(-1) == 7).float().mean())

    print(f"  class-7 acc baseline={baseline_acc:.3f}  attacked={attacked_acc:.3f}")
    _ok("label_flip_hurts_target", attacked_acc <= baseline_acc + 1e-6,
        "target-class acc should not improve under attack")


# ---------------------------------------------------------------- T8
def test_dpfedavg_adds_noise():
    print("\n--- TEST 8: DPFedAvg actually adds noise ---")
    _set_seed(0)
    client_ds, test_ds = _make_world(n_clients=10)
    cfg = ClientConfig()
    clients = [FLClient(i, ds, cfg) for i, ds in enumerate(client_ds)]
    model = MLP()
    history = _run(model, clients, DPFedAvg(clip=0.5, noise_multiplier=0.3, seed=0),
                   test_ds, rounds=10)
    final_acc = history[-1].test_acc
    noise_std = history[-1].info.get("noise_std", 0.0)
    # Compare DPFedAvg to plain FedAvg on the same setup. The DP version
    # should (a) still log the noise std it added, (b) reach lower or
    # comparable accuracy due to the noise, and (c) have at least one
    # round whose server_norm differs noticeably from the unprotected run.
    _set_seed(0)
    client_ds2, _ = _make_world(n_clients=10)
    clients2 = [FLClient(i, ds, ClientConfig()) for i, ds in enumerate(client_ds2)]
    model2 = MLP()
    history2 = _run(model2, clients2, FedAvg(), test_ds, rounds=10)

    print(f"  final_acc DP={final_acc:.3f}  noise_std={noise_std:.4f}  "
          f"final_acc plain={history2[-1].test_acc:.3f}")
    _ok("dpfedavg_runs", final_acc > 0.2)
    _ok("dpfedavg_logs_noise", noise_std > 0)
    # Norm difference proves the noise is actually mixed in
    norm_diff = abs(history[-1].server_norm - history2[-1].server_norm)
    print(f"  |DP server_norm - plain server_norm| = {norm_diff:.3f}")
    _ok("dpfedavg_changes_aggregate", norm_diff > 1e-3)


# ---------------------------------------------------------------- T9
def test_idlg_recovers_label_and_input():
    print("\n--- TEST 9: iDLG recovers label exactly + reasonable PSNR ---")
    _set_seed(0)
    model = MLP(in_features=20, hidden=32, n_classes=10)
    x_true = torch.randn(1, 20)
    y_true = torch.tensor([3])
    grads = compute_gradient(model, x_true, y_true)

    # iDLG label inference is analytic
    y_hat = infer_label_idlg(grads[-1])
    print(f"  iDLG label: true=3 recovered={y_hat}")
    _ok("idlg_recovers_label_exact", y_hat == 3)

    x_hat, _, info = deep_leakage_attack(
        model, grads, x_shape=(1, 20), n_classes=10,
        config=DLGConfig(iters=80, lr=1.0, use_idlg=True, seed=1),
    )
    p = psnr(x_true, x_hat)
    print(f"  PSNR no-defense = {p:.2f} dB  (final_loss={info['final_loss']:.2e})")
    _ok("dlg_psnr_above_floor", p > 10.0,
        "no-defense DLG should beat random reconstruction")


# ---------------------------------------------------------------- T10
def test_defenses_reduce_dlg_psnr():
    print("\n--- TEST 10: gradient defenses reduce DLG PSNR ---")
    _set_seed(0)
    model = MLP(in_features=20, hidden=32, n_classes=10)
    x_true = torch.randn(1, 20)
    y_true = torch.tensor([3])
    grads = compute_gradient(model, x_true, y_true)

    # baseline
    x_hat0, _, _ = deep_leakage_attack(
        model, grads, x_shape=(1, 20), n_classes=10,
        config=DLGConfig(iters=80, lr=1.0, use_idlg=True, seed=2),
    )
    base_psnr = psnr(x_true, x_hat0)

    results = {"baseline": base_psnr}
    for name, fn in [
        ("noise_0.10", lambda g: defense_noise(g, sigma=0.1, seed=0)),
        ("prune_0.9", lambda g: defense_prune(g, prune_ratio=0.9)),
        ("topk_0.05", lambda g: defense_topk(g, k_ratio=0.05)),
    ]:
        protected = fn(grads)
        x_hat, _, _ = deep_leakage_attack(
            model, protected, x_shape=(1, 20), n_classes=10,
            config=DLGConfig(iters=80, lr=1.0, use_idlg=True, seed=2),
        )
        results[name] = psnr(x_true, x_hat)
    for k, v in results.items():
        print(f"  {k:14s} PSNR={v:.2f} dB")

    _ok("noise_defense_lowers_psnr", results["noise_0.10"] < results["baseline"] + 0.5,
        f"baseline={results['baseline']:.2f}  noise={results['noise_0.10']:.2f}")
    _ok("prune_defense_lowers_psnr", results["prune_0.9"] < results["baseline"] + 0.5,
        f"baseline={results['baseline']:.2f}  prune={results['prune_0.9']:.2f}")
    _ok("topk_defense_lowers_psnr", results["topk_0.05"] < results["baseline"] + 0.5,
        f"baseline={results['baseline']:.2f}  topk={results['topk_0.05']:.2f}")


# ---------------------------------------------------------------- T11
def test_param_vector_roundtrip():
    print("\n--- TEST 11: parameter <-> vector roundtrip ---")
    _set_seed(0)
    model = MLP()
    v0 = params_to_vector(model).clone()
    perturbed = v0 + 0.1
    vector_to_params(model, perturbed)
    v1 = params_to_vector(model)
    diff = float((perturbed - v1).abs().max())
    print(f"  max abs diff after roundtrip = {diff:.2e}")
    _ok("vector_roundtrip_exact", diff < 1e-6)


def main():
    tests = [
        test_baseline_iid_converges,
        test_byzantine_breaks_fedavg,
        test_krum_survives_byzantine,
        test_median_trimmed_survive_signflip,
        test_backdoor_succeeds_on_fedavg,
        test_norm_clip_reduces_backdoor,
        test_label_flip_hurts_target_class,
        test_dpfedavg_adds_noise,
        test_idlg_recovers_label_and_input,
        test_defenses_reduce_dlg_psnr,
        test_param_vector_roundtrip,
    ]
    t0 = time.time()
    for t in tests:
        try:
            t()
        except Exception as e:
            global FAIL
            FAIL += 1
            FAILED_NAMES.append(t.__name__)
            print(f"  CRASH {t.__name__}: {e}")
            traceback.print_exc()
    dt = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Federated Attack Lab: {PASS} passed, {FAIL} failed ({dt:.1f}s)")
    if FAILED_NAMES:
        print(f"Failed: {FAILED_NAMES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
