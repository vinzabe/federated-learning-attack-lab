# Threat model & scope

## What this is
A lab for reasoning about two federated-learning threats — model poisoning and
gradient-leakage (privacy) — and the defenses against them, with an emphasis on how
a defense for one threat behaves against the other.

## Threats modeled
- **Poisoning:** one malicious client sends a boosted, reversed update to degrade the
  global model. Measured by test accuracy of the poisoned global model.
- **Gradient inversion (privacy):** an adversary who sees an honest client's
  individual update (e.g. the server running robust aggregation) reconstructs the
  input. Measured as |cosine| between the recovered direction and the true input.

## Defenses modeled
- **Robust aggregation:** coordinate median, trimmed mean, Krum.
- **Differential privacy (flavoured):** per-update L2 clip + Gaussian noise.

## What the lab establishes
- Robust aggregation stops poisoning but provides zero privacy (it requires per-client
  visibility).
- DP's clip and noise are separable defenses: clip → poison-robustness, noise →
  privacy. Mistuning them as one reopens poisoning.
- Gradient inversion is exact at batch size 1 and dilutes with batch size.

## Limits — where the claims stop
- **Model is logistic regression on synthetic data.** Chosen because it is where the
  "gradients are safe" intuition is strongest and the mechanisms are provable. Deep
  non-linear networks need a LEARNED inversion attack; the exact-scalar-multiple
  result is specific to (generalized) linear models. The mechanisms transfer; the
  numbers do not.
- **DP here is DP-flavoured, not certified.** Clip + Gaussian noise, but the lab does
  not compute or claim an (epsilon, delta). Do not cite a matrix cell as a formal
  privacy guarantee.
- **One malicious client.** Robust aggregation's guarantees degrade with more
  colluding attackers (Krum tolerates a bounded fraction); the lab does not sweep the
  attacker fraction.
- **Plaintext robust aggregation.** Cryptographic robust aggregation / secure enclaves
  can reconcile robustness and privacy; the lab models the common plaintext
  deployment and says so in ADR 0003.

## Intended use
Education and defensive design: to stop practitioners concluding that one defense
hardens federated learning. Not a certification tool and not an attack toolkit
against deployed systems.

## Reporting
If a defense in the matrix appears to defend a threat it should not (or vice versa)
due to a measurement flaw, report to **gabejar@usa.com**.
