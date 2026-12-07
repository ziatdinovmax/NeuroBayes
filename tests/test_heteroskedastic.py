"""
The variance head is trained as a *variance* by DeterministicNN's heteroskedastic
loss; the Bayesian heteroskedastic models must interpret it the same way.
"""
import sys

import pytest
import numpy as onp
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro import handlers

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.flax_nets.deterministic_nn import DeterministicNN


def run_model(model_fn, X, y, sub):
    seeded = handlers.seed(model_fn, rng_seed=0)
    return handlers.trace(handlers.substitute(seeded, data=sub)).get_trace(X, y)


def full_bnn_substitutions(trace, params):
    """Map every 'nn/<path>' weight site to the pretrained value at that path."""
    sub = {}
    for name, site in trace.items():
        if site["type"] == "sample" and name.startswith("nn/"):
            value = params
            for key in name[3:].split("."):
                value = value[key]
            sub[name] = value
    return sub


@pytest.fixture(scope="module")
def mlp_data():
    rng = onp.random.default_rng(0)
    X = onp.linspace(0, 1, 40)[:, None]
    y = onp.sin(4 * X[:, 0]) + rng.standard_normal(40) * (0.05 + 0.3 * X[:, 0])
    net = nb.FlaxMLP2Head([8, 8], 1)
    det = DeterministicNN(net, (1,), loss="heteroskedastic")
    det.train(X, y, 200)
    return net, det, jnp.asarray(X), jnp.asarray(y)[:, None]


def deterministic_nll(det, X, y):
    """Total Gaussian NLL implied by the deterministic heteroskedastic training loss."""
    loss = det.heteroskedastic_loss(det.state.params, X, y, rngs={"dropout": jax.random.PRNGKey(0)})
    return y.size * (loss + 0.5 * jnp.log(2 * jnp.pi))


def test_partial_bnn_matches_deterministic_training_objective(mlp_data):
    net, det, X, y = mlp_data
    _, var_det = det.predict(X)
    p = det.state.params
    model = nb.HeteroskedasticPartialBNN(net, deterministic_weights=p,
                                         probabilistic_layer_names=["MeanHead", "VarianceHead"])
    sub = {f"{h}/{h}.{k}": p[f"MLPLayerModule_{i}"][h][k]
           for i, h in [(2, "MeanHead"), (3, "VarianceHead")] for k in ("kernel", "bias")}
    tr = run_model(model.model, X, y, sub)

    assert jnp.allclose(tr["sig"]["value"], jnp.sqrt(var_det), rtol=1e-5)
    nll = -tr["y"]["fn"].log_prob(tr["y"]["value"]).sum()
    assert jnp.allclose(nll, deterministic_nll(det, X, y), rtol=1e-5)


@pytest.mark.parametrize("arch", ["mlp", "conv"])
def test_full_bnn_with_pretrained_priors(arch, mlp_data):
    if arch == "mlp":
        net, det, X, y = mlp_data
    else:
        X = jax.random.normal(jax.random.PRNGKey(0), (12, 8, 8, 1))
        y = X.mean(axis=(1, 2, 3))[:, None]
        net = nb.FlaxConvNet2Head(input_dim=2, conv_layers=[2], fc_layers=[4], target_dim=1)
        det = DeterministicNN(net, X.shape[1:], loss="heteroskedastic")
        det.train(X, y[:, 0], 5)
    _, var_det = det.predict(X)

    # used to fail with KeyError: 'MLPLayerModule_0'
    model = nb.HeteroskedasticBNN(net, pretrained_priors=det.state.params)
    seeded_trace = handlers.trace(handlers.seed(model.model, 0)).get_trace(X, y)
    sub = full_bnn_substitutions(seeded_trace, det.state.params)
    tr = run_model(model.model, X, y, sub)
    assert jnp.allclose(tr["sig"]["value"], jnp.sqrt(var_det), rtol=1e-5)
    # the prior of each weight is centred at its pretrained value
    for name, value in sub.items():
        assert jnp.allclose(tr[name]["fn"].mean, value)


def test_full_bnn_pretrained_priors_fit_and_predict(mlp_data):
    net, det, X, y = mlp_data
    model = nb.HeteroskedasticBNN(net, pretrained_priors=det.state.params)
    model.fit(X, y[:, 0], num_warmup=20, num_samples=20, progress_bar=False)
    mean, var = model.predict(X)
    noise_std, noise_std_var = model.predict_noise(X)
    assert mean.shape == var.shape == noise_std.shape == noise_std_var.shape == (40, 1)
    assert jnp.all(noise_std > 0)


def test_variance_model_is_a_variance():
    def variance_model(X, params):
        return params["a"] * jnp.ones((X.shape[0], 1))

    def variance_model_prior():
        return {"a": numpyro.sample("a", dist.LogNormal(0.0, 1.0))}

    model = nb.VarianceModelHeteroskedasticBNN(nb.FlaxMLP([4], 1), variance_model, variance_model_prior)
    X = jnp.linspace(0, 1, 10)[:, None]
    tr = run_model(model.model, X, jnp.zeros((10, 1)), {"a": 4.0})
    assert jnp.allclose(tr["sig"]["value"], 2.0)


def test_zero_variance_gives_finite_scale_and_gradients():
    from numpyro.infer.util import log_density

    def variance_model(X, params):
        return params["a"] * jnp.zeros((X.shape[0], 1))     # variance exactly 0

    def variance_model_prior():
        return {"a": numpyro.sample("a", dist.LogNormal(0.0, 1.0))}

    model = nb.VarianceModelHeteroskedasticBNN(nb.FlaxMLP([4], 1), variance_model, variance_model_prior)
    X = jnp.linspace(0, 1, 10)[:, None]
    y = jnp.zeros((10, 1))
    tr = run_model(model.model, X, y, {"a": 1.0})
    assert jnp.all(jnp.isfinite(tr["sig"]["value"])) and jnp.all(tr["sig"]["value"] > 0)

    weights = {k: v["value"] for k, v in tr.items() if k.startswith("nn/")}

    def logp(a):
        return log_density(model.model, (X, y), {}, {**weights, "a": a})[0]

    assert jnp.isfinite(jax.grad(logp)(1.0))
