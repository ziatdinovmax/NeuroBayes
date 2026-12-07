import sys

import numpy as onp
import jax.numpy as jnp

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.utils import metrics


def test_point_metrics():
    y_true = jnp.array([0.0, 1.0, 2.0, 3.0])
    y_pred = jnp.array([0.0, 2.0, 2.0, 1.0])
    assert jnp.isclose(metrics.mse(y_pred, y_true), 5 / 4)
    assert jnp.isclose(metrics.rmse(y_pred, y_true), jnp.sqrt(5 / 4))
    assert jnp.isclose(metrics.mae(y_pred, y_true), 3 / 4)


def test_nlpd_matches_gaussian_logpdf_and_does_not_mutate_input():
    y = onp.array([0.5, -1.0, 2.0])
    mu = onp.array([0.0, 0.0, 1.0])
    var = onp.array([1.0, 4.0, 0.25])
    var_before = var.copy()
    expected = -onp.mean(-0.5 * onp.log(2 * onp.pi * var) - 0.5 * (y - mu) ** 2 / var)
    assert jnp.isclose(metrics.nlpd(y, mu, var, eps=0.0), expected)
    metrics.nlpd(y, mu, var)
    assert onp.array_equal(var, var_before)


def test_coverage():
    mean = jnp.zeros(4)
    var = jnp.ones(4)
    y = jnp.array([0.0, 1.0, 1.95, 2.5])     # 3 of 4 inside +/- 1.96
    assert jnp.isclose(metrics.coverage(y, mean, var), 0.75)
    lower, upper = metrics.confidence_interval(mean, var)
    assert jnp.allclose(upper, 1.96) and jnp.allclose(lower, -1.96)
    assert jnp.isclose(metrics.coverage(y, mean, var, z=3.0), 1.0)


def test_backward_compatible_imports():
    from neurobayes.utils.utils import rmse, nlpd, coverage  # noqa: F401
    assert nb.utils.rmse is metrics.rmse
    assert nb.utils.coverage is metrics.coverage
