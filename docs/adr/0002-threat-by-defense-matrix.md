# 2. Evaluate defenses as a threat-by-defense matrix, not a single score

Date: 2026-08-24
Status: Accepted

## Context
FL papers and blog posts tend to report one defense against one threat: "robust
aggregation stops poisoning" or "DP protects privacy". Evaluated in isolation, each
looks like a solution, and practitioners conclude that adding one hardens the system.

## Decision
Score every defense against BOTH threats at once and present a matrix: clean
accuracy, poisoned accuracy (one malicious client), and privacy leakage (gradient
inversion of an honest client's update). A defense is only credible if you can see
what it does — and fails to do — across the whole row.

## Consequences
- The matrix exposes the blind spots that per-threat reporting hides: robust
  aggregation's leakage stays at 1.0; DP's utility cost is visible; only robust+DP
  covers both, at the worst utility.
- Each cell is pinned by a test, so a refactor cannot quietly improve one number by
  regressing another without a red test.
- Cost: more compute per evaluation (every defense runs both experiments). Cheap here;
  worth budgeting for on real models.
