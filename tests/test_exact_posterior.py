"""
NUTS must recover posteriors that are known in closed form.

When the only Bayesian parameters are the weights of a linear output layer
(every other layer frozen), the observation noise is fixed and the prior is
Gaussian, the model is Bayesian linear regression on the frozen features phi(X):

    prior      theta ~ N(m0, s^2 I)                       theta = (kernel, bias)
    likelihood y ~ N(Phi theta, sigma^2 I)                 Phi = [phi(X), 1]
    posterior  theta | y ~ N(m, S),  S = (Phi'Phi / sigma^2 + I / s^2)^-1,
                                     m = S (Phi'y / sigma^2 + m0 / s^2)

The tests compare posterior samples with (m, S). This checks the whole chain:
the frozen layers, the prior means and priors_sigma, the likelihood and the
sampler. Noise is held (almost) fixed with a very narrow LogNormal prior.
"""
import numpy as np
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pytest
from numpyro.diagnostics import effective_sample_size

import neurobayes as nb

SIGMA = 0.3        # observation noise
PRIOR_SD = 0.5     # priors_sigma; small enough to pull the posterior away from least squares
N = 15
FIXED_NOISE = dist.LogNormal(np.log(SIGMA), 1e-3)


def exact_posterior(Phi, y, m0, s=PRIOR_SD, sigma=SIGMA):
    S = np.linalg.inv(Phi.T @ Phi / sigma**2 + np.eye(Phi.shape[1]) / s**2)
    m = S @ (Phi.T @ y / sigma**2 + m0 / s**2)
    return m, S


def assert_matches(samples, m, S, num_chains=1):
    """samples: (num_samples, k), chains concatenated. Effective sample sizes (ESS)
    are computed per chain, so several chains also check between-chain agreement.

    - means within 4.5 Monte Carlo standard errors, sd / sqrt(ESS);
    - standard deviations within 10%;
    - correlations within 4.5 standard errors on Fisher's z scale: atanh(r) has
      standard error 1 / sqrt(n - 3), with n the ESS of the product of the two
      standardized components. (NUTS draws can be anticorrelated, so the ESS of each
      component alone overstates what the samples say about their correlation.)
      Calibrated on 8 MCMC keys x 7 tests: the largest value was 3.3.
    """
    samples = np.asarray(samples, np.float64)
    def by_chain(x):
        return x.reshape(num_chains, -1, *x.shape[1:])
    sd = np.sqrt(np.diag(S))
    ess = np.asarray(effective_sample_size(by_chain(samples)))
    assert np.all(ess > 300), ess
    z = (samples.mean(0) - m) / (sd / np.sqrt(ess))
    assert np.all(np.abs(z) < 4.5), f"posterior mean off by {z} Monte Carlo SEs"
    ratio = samples.std(0) / sd
    assert np.all(np.abs(ratio - 1) < 0.1), f"posterior sd ratio {ratio}"
    r = np.clip(np.corrcoef(samples.T), -1 + 1e-12, 1 - 1e-12)
    rho = S / np.outer(sd, sd)
    std = (samples - samples.mean(0)) / samples.std(0)
    k = samples.shape[1]
    for i in range(k):
        for j in range(i + 1, k):
            n = float(effective_sample_size(by_chain(std[:, i] * std[:, j])))
            dev = abs(np.arctanh(r[i, j]) - np.arctanh(rho[i, j])) * np.sqrt(n - 3)
            assert dev < 4.5, (f"correlation of parameters {i} and {j} is {r[i, j]:.3f}, "
                               f"exact {rho[i, j]:.3f}: {dev:.1f} standard errors off")


def fit(model, X, y, **kw):
    model.fit(X, y, num_warmup=1000, num_samples=4000, priors_sigma=PRIOR_SD,
              progress_bar=False, rng_key=jax.random.PRNGKey(1), **kw)
    return model.get_samples()


def site(samples, suffix):
    keys = [k for k in samples if k.endswith(suffix)]
    assert len(keys) == 1, (suffix, list(samples))
    return np.asarray(samples[keys[0]])


def linear_data(seed=0, d=3):
    gen = np.random.default_rng(seed)
    L = np.array([[1, 0, 0], [0.8, 0.6, 0], [0.3, 0.2, 0.9]])     # correlated inputs
    X = gen.normal(size=(N, d)) @ L.T
    y = X @ np.array([0.5, -1.0, 0.8]) + 0.2 + SIGMA * gen.normal(size=N)
    return X.astype(np.float32), y.astype(np.float32), np.hstack([X, np.ones((N, 1))])


@pytest.mark.parametrize("pretrained", [False, True])
def test_bnn_linear_model(pretrained):
    X, y, Phi = linear_data()
    m0 = np.zeros(4)
    priors = None
    if pretrained:
        m0 = np.array([0.3, 0.3, -0.3, 0.5])
        priors = {"MLPLayerModule_0": {"Dense0": {"kernel": m0[:3, None], "bias": m0[3:]}}}
    model = nb.BNN(nb.FlaxMLP([], 1), noise_prior=FIXED_NOISE, pretrained_priors=priors)
    s = fit(model, X, y)
    theta = np.hstack([site(s, ".kernel")[..., 0], site(s, ".bias")])
    assert_matches(theta, *exact_posterior(Phi, y, m0))


def test_bnn_linear_model_two_chains():
    X, y, Phi = linear_data(seed=1)
    model = nb.BNN(nb.FlaxMLP([], 1), noise_prior=FIXED_NOISE)
    model.fit(X, y, num_warmup=1000, num_samples=2500, num_chains=2, priors_sigma=PRIOR_SD,
              progress_bar=False, rng_key=jax.random.PRNGKey(2))
    s = model.get_samples()
    theta = np.hstack([site(s, ".kernel")[..., 0], site(s, ".bias")])
    assert theta.shape[0] == 5000
    assert_matches(theta, *exact_posterior(Phi, y, np.zeros(4)), num_chains=2)


# Partial BNNs: everything but the output layer is frozen at deterministic weights.
# (architecture, inputs, path to the output layer's parameters, its layer name)
def _mlp():
    X = np.random.default_rng(0).uniform(-2, 2, (N, 2)).astype(np.float32)
    return nb.FlaxMLP([6], 1), X, ("MLPLayerModule_1", "Dense1"), "Dense1"


def _conv():
    X = np.random.default_rng(0).normal(size=(N, 12, 1)).astype(np.float32)
    return nb.FlaxConvNet(1, [3], [5], 1), X, ("FlaxMLP_0", "MLPLayerModule_1", "Dense1"), "Dense1"


def _transformer():
    X = np.random.default_rng(0).integers(0, 5, (N, 6)).astype(np.int32)
    net = nb.FlaxTransformer(vocab_size=5, d_model=8, nhead=2, num_layers=1,
                             dim_feedforward=16, max_seq_length=6)
    return net, X, ("FinalDense2",), "FinalDense2"


def _get(tree, path):
    for k in path:
        tree = tree[k]
    return tree


def _with_output_layer(params, path, kernel, bias):
    params = jax.tree_util.tree_map(lambda x: x, params)     # copy
    parent = _get(params, path[:-1])
    parent[path[-1]] = {"kernel": jnp.asarray(kernel), "bias": jnp.asarray(bias)}
    return params


def frozen_features(net, params, path, X):
    """phi(X): the input of the output layer. The output is linear in the output
    layer's weights, so setting its kernel to e_i and bias to 0 returns phi_i."""
    h = _get(params, path)["kernel"].shape[0]
    cols = []
    for i in range(h):
        p = _with_output_layer(params, path, np.eye(h)[:, i:i + 1], np.zeros(1))
        cols.append(np.asarray(net.apply({"params": p}, X, enable_dropout=False))[:, 0])
    return np.stack(cols, 1).astype(np.float64)


@pytest.mark.parametrize("case", [_mlp, _conv, _transformer], ids=["mlp", "conv1d", "transformer"])
def test_partial_bnn_output_layer(case):
    net, X, path, name = case()
    params = net.init(jax.random.PRNGKey(0), X[:1])["params"]
    phi = frozen_features(net, params, path, X)
    gen = np.random.default_rng(3)
    y = (phi @ gen.normal(size=phi.shape[1]) + 0.1 + SIGMA * gen.normal(size=N)).astype(np.float32)

    model = nb.PartialBNN(net, deterministic_weights=params, probabilistic_layer_names=[name],
                          noise_prior=FIXED_NOISE)
    s = fit(model, X, y)
    theta = np.hstack([site(s, "kernel")[..., 0], site(s, "bias")])
    out = _get(params, path)
    m0 = np.concatenate([np.asarray(out["kernel"])[:, 0], np.asarray(out["bias"])])
    assert_matches(theta, *exact_posterior(np.hstack([phi, np.ones((N, 1))]), y, m0))


def test_partial_bnn_neuron_level():
    """Only some output-layer weights (and the bias they feed) are Bayesian; the
    frozen weights contribute a fixed offset."""
    net, X, path, name = _mlp()
    params = net.init(jax.random.PRNGKey(0), X[:1])["params"]
    phi = frozen_features(net, params, path, X)
    gen = np.random.default_rng(4)
    y = (phi @ gen.normal(size=phi.shape[1]) + SIGMA * gen.normal(size=N)).astype(np.float32)

    chosen = [0, 2, 5]
    model = nb.PartialBNN(net, deterministic_weights=params, probabilistic_layer_names=[name],
                          probabilistic_neurons={name: [(i, 0) for i in chosen]},
                          noise_prior=FIXED_NOISE)
    s = fit(model, X, y)
    theta = np.hstack([s[f"{name}_kernel_prob"], s[f"{name}_bias_prob"]])

    kernel, bias = np.asarray(_get(params, path)["kernel"])[:, 0], np.asarray(_get(params, path)["bias"])
    frozen = [i for i in range(len(kernel)) if i not in chosen]
    offset = phi[:, frozen] @ kernel[frozen]
    Phi = np.hstack([phi[:, chosen], np.ones((N, 1))])
    m0 = np.concatenate([kernel[chosen], bias])
    assert_matches(theta, *exact_posterior(Phi, y - offset, m0))
