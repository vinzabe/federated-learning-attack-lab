import numpy as np
import pytest

from flab.defense.aggregation import coordinate_median, krum, mean, trimmed_mean
from flab.defense.dp import DPConfig, clip_grad, privatize


def test_median_resists_a_single_outlier_but_mean_does_not():
    honest = np.ones((5, 3))
    poisoned = np.vstack([honest, np.full((1, 3), 1000.0)])
    assert np.allclose(coordinate_median()(poisoned), 1.0)
    assert mean()(poisoned).max() > 100  # mean is dragged by the outlier


def test_trimmed_mean_drops_extremes():
    grads = np.array([[0.0], [1.0], [1.0], [1.0], [100.0]])
    assert np.isclose(trimmed_mean(1)(grads)[0], 1.0)


def test_krum_selects_an_honest_update():
    honest = np.ones((5, 3)) + np.random.default_rng(0).normal(0, 0.01, (5, 3))
    grads = np.vstack([honest, np.full((1, 3), 50.0)])
    picked = krum(1)(grads)
    assert np.linalg.norm(picked - 1.0) < 1.0  # not the poisoned far update


def test_clip_bounds_norm():
    g = np.array([3.0, 4.0])  # norm 5
    assert np.isclose(np.linalg.norm(clip_grad(g, 1.0)), 1.0)
    assert np.allclose(clip_grad(g, 10.0), g)  # under bound, unchanged


def test_dp_validation():
    with pytest.raises(ValueError, match="clip"):
        DPConfig(clip=0.0)
    with pytest.raises(ValueError, match="sigma"):
        DPConfig(sigma=-1.0)


def test_privatize_noise_is_seeded():
    rng1 = np.random.default_rng(3)
    rng2 = np.random.default_rng(3)
    cfg = DPConfig(clip=1.0, sigma=2.0)
    g = np.array([0.1, 0.2, 0.3])
    assert np.allclose(privatize(g, cfg, rng1), privatize(g, cfg, rng2))


def test_trimmed_mean_falls_back_to_median_when_over_trimmed():
    grads = np.array([[1.0], [2.0], [3.0]])
    # trim=2 would remove everything; fall back to median
    assert np.isclose(trimmed_mean(2)(grads)[0], 2.0)


def test_krum_falls_back_when_too_few_clients():
    grads = np.array([[1.0], [2.0]])  # n=2, cannot form Krum neighbourhood
    out = krum(1)(grads)
    assert np.isclose(out[0], 1.5)  # median fallback
