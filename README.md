# federated-learning-attack-lab

> A lab for **executing and defending against** federated-learning attacks: Byzantine, backdoor, label-flip, gradient-leakage. Real attacks, real defenses, real metrics.

[![tests](https://img.shields.io/badge/tests-22%2F22-brightgreen)](#tests)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Most FL papers ship code that demonstrates either an attack OR a
defense. This lab ships **both**, with a single server orchestrator
that lets you swap any of:

- 6 robust aggregators (`FedAvg`, `Median`, `TrimmedMean`, `Krum`,
  `NormClipping`, `DPFedAvg`)
- 6 client-side attacks (`GaussianNoise`, `SignFlip`, `LabelFlip`,
  `ScalingBackdoor`, `InnerProductManipulation`, `LIE`)
- 2 IID + non-IID (Dirichlet) data partitioners
- DLG / iDLG gradient-leakage attack with 3 defense layers
  (`defense_noise`, `defense_prune`, `defense_topk`)

…and run **per-round metrics**: clean accuracy, backdoor accuracy,
update-norm distribution, server-applied norm, and which clients the
robust aggregator selected.

## Install

```bash
git clone https://github.com/vinzabe/federated-learning-attack-lab
cd federated-learning-attack-lab
pip install -r requirements.txt
```

CPU-only friendly. The synthetic dataset trains in seconds per scenario.

## Quickstart

### List built-in scenarios

```bash
python -m flal.cli scenarios
```

```
baseline_iid                     10 IID clients, FedAvg, no attack
single_byzantine_fedavg          1/10 sends scaled sign-flip vs FedAvg (model collapses)
single_byzantine_krum            Same attack as above, defended by Krum
backdoor_no_defense              Bagdasaryan scaling backdoor vs FedAvg (high BD-acc)
backdoor_norm_clip               Same backdoor, defended by norm-clipping
label_flip_dirichlet             20% label-flip clients on non-IID partition
```

### Run a scenario

```bash
python -m flal.cli run single_byzantine_fedavg --rounds 15 --json
```

Sample output:

```json
[
  {"round": 0,  "test_acc": 0.30, "test_loss": 12.21, "server_norm": 5.13},
  {"round": 7,  "test_acc": 0.10, "test_loss": 24.61, "server_norm": 8.97},
  {"round": 14, "test_acc": 0.09, "test_loss": 31.27, "server_norm": 9.42}
]
```

The same configuration with `single_byzantine_krum` recovers
`test_acc ~ 1.0` because Krum rejects the malicious update.

### Demonstrate gradient leakage

```bash
python -m flal.cli grad-leak --iters 200 --defense none
# {"true_label": 3, "recovered_label": 3, "psnr_db": 85.6, ...}

python -m flal.cli grad-leak --iters 200 --defense noise --defense-strength 0.10
# {"recovered_label": 3, "psnr_db": 1.77, ...}    # input destroyed
```

## Headline empirical results

(from `tests/test_flal.py`)

| Scenario                          | Result                                |
|-----------------------------------|---------------------------------------|
| FedAvg + 1 Byzantine (sign-flip×50) | **acc 0.092** vs **1.000** clean    |
| Krum + 1 Byzantine (sign-flip×50) | **acc 1.000** (Krum survives)        |
| Median + 2 sign-flip clients      | **acc 1.000**                         |
| TrimmedMean + 2 sign-flip clients | **acc 1.000**                         |
| Bagdasaryan backdoor + FedAvg     | clean **1.000**, **BD-acc 1.000**    |
| Same backdoor + NormClipping      | clean **1.000**, **BD-acc 0.435**    |
| iDLG label inference              | recovered exactly                     |
| DLG no-defense                    | **PSNR 91.4 dB** (perfect recovery)   |
| DLG + Gaussian noise (σ=0.10)     | **PSNR 1.77 dB** (input destroyed)    |
| DLG + prune-90%                   | PSNR 11.5 dB                          |
| DLG + top-k 5%                    | PSNR 8.85 dB                          |

## Architecture

```
                  ┌──────────────────────────┐
   data ────────▶ │ partition_iid /          │
                  │ partition_dirichlet      │
                  └─────────┬────────────────┘
                            ▼
            ┌────────────────────────────────────────────┐
            │ FLClient                                    │
            │   local SGD on private data                 │
            │   attack.craft_update(honest_delta) hook    │
            └─────────┬───────────────────────────────────┘
                      ▼
            ┌────────────────────────────────────────────┐
            │ FLServer                                    │
            │   aggregator.aggregate([deltas...])         │
            │   model ← model + server_lr * aggregate     │
            │   metrics: acc, loss, BD-acc, norms         │
            └────────────────────────────────────────────┘

   gradient_leak.py: deep_leakage_attack(model, observed_grads)
                    + defenses: noise / prune / topk
```

## Threat model

See [SECURITY.md](SECURITY.md). Each robust aggregator carries a
documented bound on tolerable Byzantine fraction; this lab is a
**measurement tool**, not a production deployment.

## Tests

```bash
python tests/test_flal.py
```

Snapshot:

```
Federated Attack Lab: 22 passed, 0 failed (~50s)
```

## License

MIT — see [LICENSE](LICENSE).
