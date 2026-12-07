"""
Metrics for evaluating predictions and their uncertainty.
"""
from typing import Tuple

import jax.numpy as jnp

__all__ = ["mse", "rmse", "mae", "nlpd", "confidence_interval", "coverage"]


def mse(y_pred: jnp.ndarray, y_true: jnp.ndarray) -> jnp.ndarray:
    """Mean squared error between true and predicted values."""
    return jnp.mean((jnp.asarray(y_true) - jnp.asarray(y_pred)) ** 2)


def rmse(y_pred: jnp.ndarray, y_true: jnp.ndarray) -> jnp.ndarray:
    """Root mean squared error between true and predicted values."""
    return jnp.sqrt(mse(y_pred, y_true))


def mae(y_pred: jnp.ndarray, y_true: jnp.ndarray) -> jnp.ndarray:
    """Mean absolute error between true and predicted values."""
    return jnp.mean(jnp.abs(jnp.asarray(y_true) - jnp.asarray(y_pred)))


def nlpd(y: jnp.ndarray, mu: jnp.ndarray, sigma_squared: jnp.ndarray,
         eps: float = 1e-6) -> jnp.ndarray:
    """
    Negative log predictive density of observations y under Gaussian predictive
    distributions with means mu and variances sigma_squared (averaged over points).
    """
    var = jnp.asarray(sigma_squared) + eps
    log_prob = -0.5 * jnp.log(2 * jnp.pi * var) - 0.5 * (jnp.asarray(y) - jnp.asarray(mu)) ** 2 / var
    return -jnp.mean(log_prob)


def confidence_interval(mean: jnp.ndarray, var: jnp.ndarray, z: float = 1.96
                        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Lower and upper bounds mean -/+ z * std (z=1.96 gives a 95% interval)."""
    std = jnp.sqrt(jnp.asarray(var))
    return mean - z * std, mean + z * std


def coverage(y_true: jnp.ndarray, y_pred_mean: jnp.ndarray, y_pred_var: jnp.ndarray,
             z: float = 1.96) -> jnp.ndarray:
    """
    Coverage probability: fraction of y_true inside the interval mean -/+ z * std.
    For well-calibrated predictions this is about 0.95 at the default z=1.96.
    """
    lower, upper = confidence_interval(jnp.asarray(y_pred_mean), y_pred_var, z)
    y_true = jnp.asarray(y_true)
    return jnp.mean((y_true >= lower) & (y_true <= upper))
