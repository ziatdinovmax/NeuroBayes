"""
Acquisition functions for active learning and Bayesian optimization with
(partially) Bayesian neural networks.
"""
from typing import Callable, Dict, Optional, Tuple, Union

import jax.numpy as jnp
import jax.random as jra
import numpy as np

__all__ = ["thompson_sampling"]


def thompson_sampling(model,
                      X_candidates: jnp.ndarray,
                      rng_key: Optional[jnp.ndarray] = None,
                      batch_size: int = 1,
                      maximize: bool = True,
                      objective: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
                      samples: Optional[Dict[str, jnp.ndarray]] = None,
                      return_values: bool = False
                      ) -> Union[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
    """
    Thompson sampling over a finite set of candidate inputs.

    For each of `batch_size` distinct posterior draws, the network function defined
    by that draw is evaluated on all candidates and its best candidate is chosen.
    Candidates already chosen by an earlier draw in the batch are skipped, so the
    returned indices are distinct.

    Works with fitted regression models that have a "mu" site: BNN, PartialBNN
    (and PartialBayesianMLP/ConvNet/Transformer), HeteroskedasticBNN and
    HeteroskedasticPartialBNN.

    Args:
        model: a fitted model
        X_candidates: candidate inputs, in the same format as for model.predict()
        rng_key: JAX PRNG key used to pick the posterior draws. Defaults to PRNGKey(0).
        batch_size: number of candidates to select (one posterior draw each)
        maximize: select the maximum (True) or minimum (False) of the objective
        objective: maps network outputs of shape (..., target_dim) to scores of
            shape (...). Required when target_dim > 1; by default the single output
            is used.
        samples: posterior samples to draw from. Defaults to model.get_samples().
        return_values: also return each chosen candidate's objective value under
            the posterior draw that chose it

    Returns:
        Indices into X_candidates of shape (batch_size,), and optionally their values.

    Example:
        >>> model = nb.PartialBNN(nb.FlaxMLP([32, 16, 8], 1), num_probabilistic_layers=1)
        >>> model.fit(X_measured, y_measured)
        >>> idx = nb.utils.thompson_sampling(model, X_domain, rng_key=jra.PRNGKey(1))
        >>> x_next = X_domain[idx[0]]
    """
    if not getattr(model, "is_regression", True):
        raise ValueError("thompson_sampling supports regression models only")
    samples = model.get_samples() if samples is None else samples
    num_draws = next(iter(samples.values())).shape[0]
    X = model.set_data(jnp.asarray(X_candidates))
    if not 1 <= batch_size <= min(num_draws, X.shape[0]):
        raise ValueError(f"batch_size must be between 1 and min(number of posterior draws, "
                         f"number of candidates) = {min(num_draws, X.shape[0])}")

    key_draws, key_pred = jra.split(jra.PRNGKey(0) if rng_key is None else rng_key)
    draws = jra.choice(key_draws, num_draws, shape=(batch_size,), replace=False)
    subset = {k: v[draws] for k, v in samples.items()}
    f = model.sample_from_posterior(key_pred, X, subset, return_sites=["mu"])["mu"]
    f = f.reshape(batch_size, X.shape[0], -1)          # (draws, candidates, target_dim)

    if objective is not None:
        scores = objective(f)
    elif f.shape[-1] == 1:
        scores = f[..., 0]
    else:
        raise ValueError(f"The model has {f.shape[-1]} outputs; pass an `objective` "
                         "that maps them to a single score")
    scores = np.asarray(scores)
    if scores.shape != (batch_size, X.shape[0]):
        raise ValueError(f"objective must return shape (batch, candidates) = "
                         f"{(batch_size, X.shape[0])}, got {scores.shape}")

    signed = scores if maximize else -scores
    chosen, values = [], []
    for d in range(batch_size):
        order = np.argsort(-signed[d], kind="stable")
        best = next(int(i) for i in order if int(i) not in chosen)
        chosen.append(best)
        values.append(scores[d, best])

    idx = jnp.array(chosen)
    return (idx, jnp.array(values)) if return_values else idx
