
from flab.data import make_federation
from flab.defense.aggregation import NAMED
from flab.defense.dp import DPConfig
from flab.lab import (
    Defense,
    defense_matrix,
    poisoning_accuracy,
    privacy_leakage,
)


def _row(rows, name):
    return next(r for r in rows if r.defense == name)


def test_robust_aggregation_defends_poison_but_leaks_fully():
    # THE HEADLINE: median neutralises the attacker (poisoned ~ clean) yet leakage
    # stays at a perfect 1.0 — robust aggregation buys zero privacy because it must
    # inspect each client's individual update.
    rows = defense_matrix(seed=0)
    median = _row(rows, "robust (median)")
    assert median.poisoned_accuracy >= median.clean_accuracy - 0.05  # poison stopped
    assert median.privacy_leakage > 0.99                              # full leak


def test_mean_aggregation_is_wrecked_by_poison():
    rows = defense_matrix(seed=0)
    none = _row(rows, "none (mean)")
    assert none.clean_accuracy - none.poisoned_accuracy > 0.2  # big drop


def test_dp_defends_privacy_at_a_utility_cost():
    rows = defense_matrix(seed=0)
    dp = _row(rows, "DP only")
    none = _row(rows, "none (mean)")
    assert dp.privacy_leakage < 0.5              # privacy defended
    assert dp.clean_accuracy < none.clean_accuracy  # utility cost


def test_dp_decomposition_clip_defends_poison_noise_defends_privacy():
    # The subtle finding: DP is two mechanisms. Clip -> poison-robustness (no
    # privacy); noise -> privacy (no poison-robustness). If they were the same
    # mechanism, loosening the clip could not reopen the poisoning door.
    fed = make_federation(seed=0)
    clip_only = Defense("c", NAMED["mean"], DPConfig(clip=0.5, sigma=0.0), dp_on=True)
    noise_only = Defense("n", NAMED["mean"], DPConfig(clip=50.0, sigma=4.0), dp_on=True)

    # clip alone: strong poison defense, but total leak
    assert poisoning_accuracy(fed, clip_only, seed=0) > 0.75
    assert privacy_leakage(fed, clip_only, seed=0) > 0.99
    # noise alone (clip loosened): privacy protected, but poison comes back
    assert privacy_leakage(fed, noise_only, seed=0) < 0.1
    assert poisoning_accuracy(fed, noise_only, seed=0) < \
        poisoning_accuracy(fed, clip_only, seed=0)


def test_matrix_is_deterministic():
    a = defense_matrix(seed=0)
    b = defense_matrix(seed=0)
    assert [r.poisoned_accuracy for r in a] == [r.poisoned_accuracy for r in b]
