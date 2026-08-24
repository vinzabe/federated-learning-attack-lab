import numpy as np

from flab.attacks.inversion import leakage, reconstruct_direction
from flab.model import gradient


def test_single_example_gradient_leaks_input_exactly():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(6)
    x = rng.standard_normal((1, 6))
    y = np.array([1.0])
    g = gradient(w, x, y)
    assert leakage(g, x[0]) > 0.999  # gradient is a scalar multiple of x


def test_batch_dilutes_leakage():
    rng = np.random.default_rng(1)
    w = rng.standard_normal(6)

    def mean_leak(batch: int) -> float:
        vals = []
        for _ in range(200):
            x = rng.standard_normal((batch, 6))
            y = (rng.uniform(size=batch) < 0.5).astype(np.float64)
            vals.append(leakage(gradient(w, x, y), x[0]))
        return float(np.mean(vals))

    assert mean_leak(1) > mean_leak(8)  # monotone dilution on average


def test_zero_gradient_recovers_nothing():
    assert reconstruct_direction(np.zeros(4)).tolist() == [0, 0, 0, 0]
    assert leakage(np.zeros(4), np.ones(4)) == 0.0


def test_poison_rejects_negative_boost():
    import pytest

    from flab.attacks.poison import sign_flip
    with pytest.raises(ValueError, match="boost"):
        sign_flip(np.ones(3), boost=-1.0)
