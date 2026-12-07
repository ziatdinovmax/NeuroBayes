import sys

import pytest
import jax
import jax.numpy as jnp

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.utils.acquisition import thompson_sampling


@pytest.fixture(scope="module")
def fitted():
    X = jnp.linspace(0, 1, 30)[:, None]
    y = 4 * X[:, 0]                         # monotone: max at x=1, min at x=0
    model = nb.PartialBNN(nb.FlaxMLP([8, 8], 1), num_probabilistic_layers=1)
    model.fit(X, y, num_warmup=100, num_samples=100, sgd_epochs=300, progress_bar=False,
              rng_key=jax.random.PRNGKey(0))
    X_cand = jnp.linspace(0, 1, 101)[:, None]
    return model, X_cand


def test_maximize_and_minimize(fitted):
    model, X_cand = fitted
    i_max = int(thompson_sampling(model, X_cand)[0])
    i_min = int(thompson_sampling(model, X_cand, maximize=False)[0])
    assert X_cand[i_max, 0] > 0.8
    assert X_cand[i_min, 0] < 0.2


def test_batch_is_distinct_and_reproducible(fitted):
    model, X_cand = fitted
    key = jax.random.PRNGKey(3)
    idx, vals = thompson_sampling(model, X_cand, rng_key=key, batch_size=5, return_values=True)
    assert idx.shape == (5,) and vals.shape == (5,)
    assert len(set(idx.tolist())) == 5
    assert jnp.array_equal(idx, thompson_sampling(model, X_cand, rng_key=key, batch_size=5))


def test_objective_and_errors(fitted):
    model, X_cand = fitted
    # objective that prefers x close to 0.5
    target = 4 * 0.5
    idx = thompson_sampling(model, X_cand, objective=lambda f: -jnp.abs(f[..., 0] - target))
    assert abs(float(X_cand[int(idx[0]), 0]) - 0.5) < 0.15
    with pytest.raises(ValueError, match="batch_size"):
        thompson_sampling(model, X_cand, batch_size=1000)
    with pytest.raises(ValueError, match="objective must return"):
        thompson_sampling(model, X_cand, objective=lambda f: f)


def test_works_with_full_bnn():
    X = jnp.linspace(0, 1, 12)[:, None]
    model = nb.BNN(nb.FlaxMLP([4], 1))
    model.fit(X, 2 * X[:, 0], num_warmup=20, num_samples=20, progress_bar=False)
    idx = thompson_sampling(model, X, batch_size=3)
    assert len(set(idx.tolist())) == 3


def test_rejects_classification():
    X = jnp.linspace(0, 1, 12)[:, None]
    model = nb.BNN(nb.FlaxMLP([4], 2), num_classes=2)
    model.fit(X, (X[:, 0] > 0.5).astype(jnp.int32), num_warmup=5, num_samples=5, progress_bar=False)
    with pytest.raises(ValueError, match="regression"):
        thompson_sampling(model, X)
