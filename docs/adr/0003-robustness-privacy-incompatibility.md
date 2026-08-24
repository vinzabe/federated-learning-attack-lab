# 3. Treat robust aggregation and privacy as architecturally in tension

Date: 2026-08-24
Status: Accepted

## Context
It is tempting to assume defenses compose: add robust aggregation AND secure
aggregation/DP and get robustness AND privacy. But robust aggregation rules
(median, trimmed-mean, Krum) operate by comparing individual client updates to reject
outliers — they require per-client visibility.

## Decision
The lab treats the two as in tension by construction: privacy leakage is measured on
the individual update the server must see to aggregate robustly, so "robust but no DP"
is scored at full leakage (1.0). We do not pretend secure aggregation and robust
aggregation combine for free.

## Consequences
- The headline result — robust aggregation defends poisoning yet leaks fully — falls
  out directly and is pinned by `test_robust_aggregation_defends_poison_but_leaks_fully`.
- It correctly warns against the common architecture "robust aggregation ⇒ hardened,
  therefore private". Reconciling the two needs cryptographic robust aggregation or
  DP on top, with the utility cost the matrix's last row makes explicit.
- Limitation: some research combines robustness and privacy with MPC/secure enclaves;
  the lab models the common plaintext-robust-aggregation deployment, and says so.
