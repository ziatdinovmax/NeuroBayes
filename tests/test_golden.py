"""
Tier-1 reference ("golden") tests: fixed inputs -> stored outputs.

They catch any change in numerical behaviour: forward passes, log densities of
every Bayesian model (priors + likelihood), a few steps of deterministic
training, SWA schedules, deterministic selection methods, metrics and MCMC
diagnostics. Weights, latent values and data come from NumPy's seeded
generator, not JAX's PRNG, so the stored numbers do not depend on the JAX
random-number implementation. MCMC trajectories are not stored here: they are
not reproducible across JAX versions (that is the job of the benchmark suite).

After an intentional change, regenerate with
    pytest tests/test_golden.py --update-golden
and commit tests/golden/test_golden.npz with the change.
"""
import sys

import pytest
import numpy as np
import jax
import jax.numpy as jnp
from numpyro import handlers
from numpyro.distributions import constraints
from numpyro.infer.util import log_density

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.flax_nets.deterministic_nn import DeterministicNN
from neurobayes.flax_nets.train_utils import create_swa_schedule
from neurobayes.flax_nets.parameter_selection import (
    select_bayesian_weights, select_bayesian_weights_conv, select_bayesian_attention_weights)
from neurobayes.utils import metrics
from neurobayes.utils.diagnostics import MCMCDiagnostics

# Forward passes and log densities agree to ~1e-6 across XLA versions; a few
# Adam steps can amplify rounding slightly more.
TOL = dict(rtol=1e-5, atol=1e-5)
TRAIN_TOL = dict(rtol=1e-4, atol=1e-5)


def rng(seed=0):
    return np.random.default_rng(seed)


def numpy_params(net, X, seed=0, scale=0.4):
    """Network parameters with the structure Flax creates, values from NumPy."""
    shapes = jax.eval_shape(lambda: net.init(jax.random.PRNGKey(0), X, enable_dropout=False))["params"]
    gen = rng(seed)
    return jax.tree_util.tree_map(
        lambda s: jnp.asarray(gen.normal(size=s.shape) * scale, dtype=jnp.float32), shapes)


def inputs(kind, seed=1):
    gen = rng(seed)
    if kind == "mlp":
        return jnp.asarray(gen.normal(size=(6, 3)), jnp.float32)
    if kind == "conv1d":
        return jnp.asarray(gen.normal(size=(4, 9, 2)), jnp.float32)
    if kind == "conv2d":
        return jnp.asarray(gen.normal(size=(4, 7, 7, 1)), jnp.float32)
    if kind == "transformer":
        return jnp.asarray(gen.integers(0, 10, size=(4, 6)), jnp.int32)
    raise ValueError(kind)


NETS = {
    "mlp": lambda: nb.FlaxMLP([6, 5], 2),
    "mlp2head": lambda: nb.FlaxMLP2Head([6, 5], 1),
    "conv1d": lambda: nb.FlaxConvNet(1, [3, 4], [5], 1),
    "conv2d": lambda: nb.FlaxConvNet(2, [3], [5], 1),
    "conv2d_2head": lambda: nb.FlaxConvNet2Head(2, [3], [5], 1),
    "transformer": lambda: nb.FlaxTransformer(vocab_size=10, d_model=8, nhead=2, num_layers=2,
                                              dim_feedforward=12, max_seq_length=6),
}
INPUT_KIND = {"mlp": "mlp", "mlp2head": "mlp", "conv1d": "conv1d", "conv2d": "conv2d",
              "conv2d_2head": "conv2d", "transformer": "transformer"}


# ----------------------------------------------------------------------------
# Forward passes
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(NETS))
def test_forward(name, golden):
    net, X = NETS[name](), inputs(INPUT_KIND[name])
    out = net.apply({"params": numpy_params(net, X)}, X, enable_dropout=False)
    for i, o in enumerate(out if isinstance(out, tuple) else (out,)):
        golden(f"out{i}", o, **TOL)


# ----------------------------------------------------------------------------
# Log densities of every Bayesian model (priors + likelihood + forward pass)
# ----------------------------------------------------------------------------

def _variance_model(X, p):
    return p["a"] * jnp.exp(p["b"] * X[:, :1])


def _variance_prior():
    import numpyro
    import numpyro.distributions as dist
    return {"a": numpyro.sample("a", dist.LogNormal(0.0, 1.0)),
            "b": numpyro.sample("b", dist.Normal(0.0, 1.0))}


def _models():
    """name -> (model factory taking pretrained params, net name, target kind)"""
    return {
        "bnn": (lambda net, p: nb.BNN(net), "mlp", "reg2"),
        "bnn_pretrained": (lambda net, p: nb.BNN(net, pretrained_priors=p), "mlp", "reg2"),
        "bnn_classification": (lambda net, p: nb.BNN(net, num_classes=2, pretrained_priors=p), "mlp", "cls"),
        "bnn_conv2d": (lambda net, p: nb.BNN(net, pretrained_priors=p), "conv2d", "reg1"),
        "pbnn_mlp_layers": (lambda net, p: nb.PartialBayesianMLP(
            net, deterministic_weights=p, num_probabilistic_layers=1), "mlp", "reg2"),
        "pbnn_mlp_neurons": (lambda net, p: nb.PartialBayesianMLP(
            net, deterministic_weights=p, probabilistic_layer_names=["Dense2"],
            probabilistic_neurons={"Dense0": [(0, 1), (2, 4), (1, 4)]}), "mlp", "reg2"),
        "pbnn_conv1d_neurons": (lambda net, p: nb.PartialBayesianConvNet(
            net, deterministic_weights=p, probabilistic_layer_names=["Dense1"],
            probabilistic_neurons={"Conv1": [(0, 1), (2, 3)]}), "conv1d", "reg1"),
        "pbnn_transformer": (lambda net, p: nb.PartialBayesianTransformer(
            net, deterministic_weights=p, probabilistic_layer_names=["FinalDense2"],
            probabilistic_neurons={"TokenEmbed": [(3, 1)],
                                   "Block1_Attention": {"query": [(0, 1, 2)], "out": [(1, 3, 5)]},
                                   "Block0_MLP_dense1": [(2, 5)]}), "transformer", "reg1"),
        "het_bnn": (lambda net, p: nb.HeteroskedasticBNN(net, pretrained_priors=p), "mlp2head", "reg1"),
        "het_pbnn": (lambda net, p: nb.HeteroskedasticPartialBNN(
            net, deterministic_weights=p, num_probabilistic_layers=1), "mlp2head", "reg1"),
        "het_pbnn_conv": (lambda net, p: nb.HeteroskedasticPartialBNN(
            net, deterministic_weights=p, num_probabilistic_layers=1), "conv2d_2head", "reg1"),
        "variance_model_bnn": (lambda net, p: nb.VarianceModelHeteroskedasticBNN(
            nb.FlaxMLP([6, 5], 1), _variance_model, _variance_prior), "mlp", "reg1"),
    }


def _targets(kind, n, seed=2):
    gen = rng(seed)
    if kind == "cls":
        return jnp.asarray(gen.integers(0, 2, size=n), jnp.int32)
    dim = 2 if kind == "reg2" else 1
    return jnp.asarray(gen.normal(size=(n, dim)), jnp.float32)


@pytest.mark.parametrize("name", list(_models()))
def test_log_density(name, golden):
    factory, net_name, target_kind = _models()[name]
    net, X = NETS[net_name](), inputs(INPUT_KIND[net_name])
    model = factory(net, numpy_params(net, X, seed=3))
    y = _targets(target_kind, X.shape[0])

    # Values for every latent site, from NumPy, in a fixed (sorted) order
    trace = handlers.trace(handlers.seed(model.model, 0)).get_trace(X, y)
    latent = sorted(k for k, s in trace.items() if s["type"] == "sample" and not s["is_observed"])
    gen = rng(4)
    values = {}
    for k in latent:
        v = gen.normal(size=trace[k]["value"].shape) * 0.3
        if trace[k]["fn"].support is constraints.positive:
            v = np.abs(v) + 0.1
        values[k] = jnp.asarray(v, jnp.float32)

    logp, tr = log_density(model.model, (X, y), {}, values)
    golden("log_density", logp, **TOL)
    for site in ("mu", "sig", "probs"):
        if site in tr:
            golden(site, tr[site]["value"], **TOL)


# ----------------------------------------------------------------------------
# Deterministic training
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("loss", ["homoskedastic", "heteroskedastic", "classification"])
def test_deterministic_training(loss, golden):
    net = {"homoskedastic": NETS["mlp"], "heteroskedastic": NETS["mlp2head"],
           "classification": NETS["mlp"]}[loss]()
    X = inputs("mlp")
    gen = rng(5)
    y = (jnp.asarray(gen.integers(0, 2, size=6)) if loss == "classification"
         else jnp.asarray(gen.normal(size=(6, 2 if loss == "homoskedastic" else 1)), jnp.float32))
    det = DeterministicNN(net, X.shape[1:], loss=loss, learning_rate=0.01,
                          swa_config={"start_pct": 0.5})
    det.state = det.state.replace(params=numpy_params(net, X, seed=6))
    det.train(X, y, epochs=20)
    out = det.predict(X)
    for i, o in enumerate(out if isinstance(out, tuple) else (out,)):
        golden(f"pred{i}", o, **TRAIN_TOL)
    golden("n_swa_snapshots", len(det.params_history), rtol=0, atol=0)


@pytest.mark.parametrize("schedule, extra", [
    ("constant", {}), ("linear", {"decay_fraction": 0.2}),
    ("cyclic", {"cycle_length": 4, "decay_fraction": 0.2}),
])
def test_swa_schedule(schedule, extra, golden):
    sched = create_swa_schedule(schedule, initial_lr=0.01, swa_lr=0.001, start_epoch=10,
                                total_epochs=30, **extra)
    lrs, collect = zip(*(sched(e) for e in range(30)))
    golden("lr", np.array(lrs), rtol=1e-12, atol=0)
    golden("collect", np.array(collect), rtol=0, atol=0)


# ----------------------------------------------------------------------------
# Selection (deterministic methods), metrics, diagnostics
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["magnitude", "gradient", "variance"])
def test_selection(method, golden):
    gen = rng(7)
    dense = gen.normal(size=(8, 6))
    conv = gen.normal(size=(3, 3, 4, 5))
    attn = {c: {"kernel": gen.normal(size=(8, 2, 4))} for c in ("query", "key", "value", "out")}
    kw = {}
    if method == "gradient":
        kw = dict(grads=gen.normal(size=dense.shape))
    if method == "variance":
        kw = dict(param_history=gen.normal(size=(5, *dense.shape)))
    golden("dense", np.array(select_bayesian_weights(dense, method, "dense", 7, **kw)), rtol=0, atol=0)

    kw_conv, kw_attn = {}, {}
    if method == "gradient":
        kw_conv = dict(grads=gen.normal(size=conv.shape))
        kw_attn = dict(grads={c: {"kernel": gen.normal(size=(8, 2, 4))} for c in attn})
    if method == "variance":
        kw_conv = dict(param_history=gen.normal(size=(5, *conv.shape)))
        kw_attn = dict(param_history={c: {"kernel": gen.normal(size=(5, 8, 2, 4))} for c in attn})
    golden("conv", np.array(select_bayesian_weights_conv(conv, method, "conv2d", 6, **kw_conv)), rtol=0, atol=0)
    sel = select_bayesian_attention_weights(attn, method, 10, **kw_attn)
    for c in sorted(sel):
        golden(f"attention_{c}", np.array(sel[c]), rtol=0, atol=0)


def test_metrics(golden):
    gen = rng(8)
    y, mu = gen.normal(size=50), gen.normal(size=50)
    var = gen.uniform(0.1, 2.0, size=50)
    golden("values", np.array([metrics.mse(mu, y), metrics.rmse(mu, y), metrics.mae(mu, y),
                               metrics.nlpd(y, mu, var), metrics.coverage(y, mu, var)]), **TOL)


def test_diagnostics(golden):
    gen = rng(9)
    chains = np.cumsum(gen.normal(size=(2, 200, 3)), axis=1) * 0.05 + gen.normal(size=(2, 200, 3))
    res = MCMCDiagnostics().analyze_samples({"Dense0_kernel_prob": jnp.asarray(chains)})
    o = res["overall"]
    golden("overall", np.array([o["rhat_mean"], o["rhat_max"], o["neff_mean"], o["neff_min"]]), rtol=1e-4, atol=1e-6)
