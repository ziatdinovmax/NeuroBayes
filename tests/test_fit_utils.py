import sys

import jax
import jax.numpy as jnp

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.flax_nets.deterministic_nn import DeterministicNN


def test_gradient_collection_runs():
    X = jnp.linspace(-1, 1, 16)[:, None]
    y = jnp.sin(3 * X[:, 0])
    det = DeterministicNN(nb.FlaxMLP([4], 1), (1,), collect_gradients=True)
    det.train(X, y, epochs=20)
    assert jax.tree_util.tree_structure(det.average_grads) == \
        jax.tree_util.tree_structure(det.state.params)


def test_single_chain_keeps_user_extra_fields():
    X = jnp.linspace(-1, 1, 10)[:, None]
    y = jnp.sin(3 * X[:, 0])
    model = nb.BNN(nb.FlaxMLP([4], 1))
    model.fit(X, y, num_warmup=10, num_samples=10, progress_bar=False,
              extra_fields=("num_steps",))
    fields = model.mcmc.get_extra_fields()
    assert "num_steps" in fields
    assert "accept_prob" in fields


def test_single_chain_accepts_extra_fields_as_string():
    X = jnp.linspace(-1, 1, 10)[:, None]
    y = jnp.sin(3 * X[:, 0])
    model = nb.BNN(nb.FlaxMLP([4], 1))
    model.fit(X, y, num_warmup=10, num_samples=10, progress_bar=False,
              extra_fields="num_steps")
    fields = model.mcmc.get_extra_fields()
    assert "num_steps" in fields
    assert "accept_prob" in fields
