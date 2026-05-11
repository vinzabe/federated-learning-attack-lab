# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **federated-learning-attack-lab**,
please report it privately. Do **not** open a public GitHub issue.

**Email:** security@vinzabe.dev (or open a GitHub Security Advisory)

Please include:
- A clear description of the issue
- Steps to reproduce (PoC preferred)
- The version / commit SHA you tested against
- Any suggested mitigation

We aim to acknowledge new reports within **72 hours** and to publish a
fix or mitigation within **30 days** for high-severity issues.

## Scope

In scope:
- A documented robust aggregator (`Krum`, `Median`, `TrimmedMean`,
  `NormClipping`, `DPFedAvg`) failing in a configuration where its
  published threat model says it should succeed
- The privacy accountant inside `DPFedAvg` reporting a noise level
  lower than what is actually injected
- Information leakage from `gradient_leak.py` defenses (`defense_noise`,
  `defense_prune`, `defense_topk`) that allows full DLG recovery
  despite the defense being "applied"
- Issues in `client.py` that allow a **benign** client's local data to
  leak via the reported delta (e.g. plaintext samples embedded)
- Path-traversal / unsafe deserialisation in any future server-side
  endpoint added to the lab

Out of scope:
- *Strong* attacks (e.g. adaptive Byzantine + collusion) breaking *weak*
  defenses (e.g. plain FedAvg) — that's the entire point of this lab
- Findings that no robust aggregator can resist >50% Byzantine clients —
  this is a known impossibility result and not a bug

## Threat model

We model cross-silo / cross-device federated learning where:

- The **server** is honest-but-curious in some scenarios (gradient-leak)
  and trusted in others (poisoning).
- A subset (`f` out of `n`) of **clients** are Byzantine. Robust
  aggregators here are correct only when documented assumptions hold:
  - `Krum`: `f < (n - 2) / 2`
  - `TrimmedMean`: `f <= trim_ratio * n / 2`
  - `Median`: `f < n / 2`
  - `NormClipping`: bounds *single-client* contribution but does not
    defeat coordinated Byzantine majorities
- Communication is over an **authenticated** channel; this lab does not
  attempt to model channel-level attacks.

The labs in `tests/test_flal.py` are **demonstrations of failure modes**.
A passing test of `test_byzantine_breaks_fedavg` is a *good* outcome —
it shows that vanilla FedAvg without robust aggregation collapses
under a single Byzantine client, motivating the use of robust
aggregators in production.

## Operational guidance

- Never deploy `FedAvg` without at least `NormClipping` if any
  client device is reachable by an attacker.
- For privacy: use `DPFedAvg` with auditable `clip` and
  `noise_multiplier`, paired with the `dp-fine-tuning-toolkit` accountant
  for end-to-end (eps, delta)-DP claims.
- Reconstruction defenses in `gradient_leak.py` should be combined with
  secure aggregation (out of scope here) — they are necessary but not
  sufficient.
- Treat `BackdoorConfig` triggers as **secrets** when running internal
  red-team exercises — logging triggers can leak attacker capability.

## Supply chain

- All Python deps pinned via `requirements.txt`
- Shared `llm_client.py` vendored (not a third-party package)

## Contact

Responsible disclosure: **g@abejar.net**
