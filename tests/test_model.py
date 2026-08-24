import numpy as np

from flab.model import accuracy, gradient, predict_proba, sgd_step, sigmoid


def test_sigmoid_bounds_and_symmetry():
    assert 0.0 < sigmoid(np.array([0.0]))[0] < 1.0
    assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5)


def test_sigmoid_no_overflow_on_extremes():
    out = sigmoid(np.array([-1e6, 1e6]))
    assert np.all(np.isfinite(out))


def test_gradient_descent_reduces_error():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 4))
    w_true = rng.standard_normal(4)
    y = (predict_proba(w_true, x) >= 0.5).astype(np.float64)
    w = np.zeros(4)
    start = accuracy(w, x, y)
    for _ in range(200):
        w = sgd_step(w, gradient(w, x, y), 0.5)
    assert accuracy(w, x, y) > start
