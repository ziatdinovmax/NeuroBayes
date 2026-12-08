"""
Tier-1 consistency tests: every Bayesian model, evaluated with each stochastic
weight at its prior mean (= the pretrained deterministic weight), must reproduce
the deterministic network it was built from, and its likelihood must agree with
the loss the deterministic network was trained with.

These are properties, not stored numbers, so they hold across JAX/Flax/NumPyro
versions. Known bugs are marked xfail(strict=True): when one is fixed, the test
starts passing, pytest reports XPASS as a failure, and the marker must be removed.
"""
import pytest
import flax
import jax
import jax.numpy as jnp
from numpyro import handlers

import neurobayes as nb
from neurobayes.flax_nets.deterministic_nn import DeterministicNN

ATOL = 1e-5


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def at_prior_mean(model_fn, *args):
    """Trace model_fn with every latent site fixed to the mean of its prior."""
    seeded = handlers.seed(model_fn, rng_seed=0)
    trace = handlers.trace(seeded).get_trace(*args)
    sub = {name: site["fn"].mean for name, site in trace.items()
           if site["type"] == "sample" and not site["is_observed"]}
    return handlers.trace(handlers.substitute(seeded, data=sub)).get_trace(*args)


def deterministic(net, X, loss="homoskedastic", seed=0):
    """An initialised (untrained) DeterministicNN; its weights are what matters here."""
    return DeterministicNN(net, X.shape[1:], loss=loss, init_random_state=seed)


def data_for(kind):
    key = jax.random.PRNGKey(0)
    if kind == "mlp":
        return jax.random.normal(key, (7, 3))
    if kind == "conv1d":
        return jax.random.normal(key, (5, 9, 2))       # odd length exercises pooling
    if kind == "conv2d":
        return jax.random.normal(key, (5, 7, 7, 1))
    if kind == "transformer":
        return jax.random.randint(key, (5, 6), 0, 10)
    raise ValueError(kind)


ARCHS = {
    "mlp": lambda t=1, cls=False: nb.FlaxMLP([6, 5], t, classification=cls),
    "conv1d": lambda t=1, cls=False: nb.FlaxConvNet(1, [3, 4], [5], t, classification=cls),
    "conv2d": lambda t=1, cls=False: nb.FlaxConvNet(2, [3], [5], t, classification=cls),
    "transformer": lambda t=1, cls=False: nb.FlaxTransformer(
        vocab_size=10, d_model=8, nhead=2, num_layers=2, dim_feedforward=12,
        max_seq_length=6, target_dim=t, classification=cls),
}


# ----------------------------------------------------------------------------
# Full BNNs with pretrained priors
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("kind", [
    "mlp", "conv1d", "conv2d",
    "transformer",
])
def test_bnn_with_pretrained_priors_reproduces_network(kind):
    X = data_for(kind)
    det = deterministic(ARCHS[kind](), X)
    model = nb.BNN(det.model, pretrained_priors=det.state.params)
    tr = at_prior_mean(model.model, X)
    assert jnp.allclose(tr["mu"]["value"], det.predict(X), atol=ATOL)


@pytest.mark.parametrize("kind", ["mlp", "transformer"])
def test_pretrained_priors_accept_frozen_dict(kind):
    """Weights from older Flax versions or checkpoint loaders come as a FrozenDict."""
    X = data_for(kind)
    det = deterministic(ARCHS[kind](), X)
    frozen = flax.core.freeze(det.state.params)
    tr = at_prior_mean(nb.BNN(det.model, pretrained_priors=frozen).model, X)
    assert jnp.allclose(tr["mu"]["value"], det.predict(X), atol=ATOL)


# ----------------------------------------------------------------------------
# Partial BNNs: layer-level and neuron-level
# ----------------------------------------------------------------------------

PARTIAL_CASES = {
    # kind: (model class, layer-level names, neuron-level selections)
    "mlp": (nb.PartialBayesianMLP, ["Dense1", "Dense2"],
            {"Dense0": [(0, 1), (2, 4)], "Dense1": [(1, 1), (5, 0)]}),
    "conv1d": (nb.PartialBayesianConvNet, ["Conv0", "Conv1", "Dense1"],
               {"Conv1": [(0, 1), (2, 3)], "Dense0": [(1, 2)]}),
    "conv2d": (nb.PartialBayesianConvNet, ["Conv0", "Dense0", "Dense1"],
               {"Conv0": [(0, 2)], "Dense1": [(3, 0)]}),
    "transformer": (nb.PartialBayesianTransformer,
                    ["TokenEmbed", "PosEmbed", "Block0_Attention", "Block0_MLP_dense1",
                     "Block1_MLP_dense2", "FinalDense1", "FinalDense2"],
                    {"TokenEmbed": [(3, 1)], "PosEmbed": [(0, 2)],
                     "Block1_Attention": {"query": [(0, 1, 2)], "out": [(1, 3, 5)]},
                     "Block0_MLP_dense2": [(4, 7)], "FinalDense1": [(2, 3)]}),
}


@pytest.mark.parametrize("kind", list(PARTIAL_CASES))
@pytest.mark.parametrize("level", ["layer", "neuron"])
def test_partial_bnn_reproduces_network(kind, level):
    X = data_for(kind)
    det = deterministic(ARCHS[kind](), X)
    cls, layer_names, neurons = PARTIAL_CASES[kind]
    if level == "layer":
        model = cls(det.model, deterministic_weights=det.state.params,
                    probabilistic_layer_names=layer_names)
    else:
        model = cls(det.model, deterministic_weights=det.state.params,
                    probabilistic_layer_names=[], probabilistic_neurons=neurons)
    tr = at_prior_mean(model.model, X)
    n_stochastic = sum(1 for s in tr.values()
                       if s["type"] == "sample" and not s["is_observed"])
    assert n_stochastic > 1, "test is vacuous: nothing was made stochastic"
    assert jnp.allclose(tr["mu"]["value"], det.predict(X), atol=ATOL)


@pytest.mark.parametrize("kind", ["mlp", "transformer"])
def test_partial_bnn_with_all_layers_probabilistic(kind):
    X = data_for(kind)
    det = deterministic(ARCHS[kind](), X)
    cls = PARTIAL_CASES[kind][0]
    total = len(cls(det.model, deterministic_weights=det.state.params,
                    num_probabilistic_layers=0).layer_configs)
    model = cls(det.model, deterministic_weights=det.state.params,
                num_probabilistic_layers=total)
    tr = at_prior_mean(model.model, X)
    assert jnp.allclose(tr["mu"]["value"], det.predict(X), atol=ATOL)


# ----------------------------------------------------------------------------
# Heteroskedastic models
# ----------------------------------------------------------------------------

HET_ARCHS = {
    "mlp": lambda: nb.FlaxMLP2Head([6, 5], 1),
    "conv2d": lambda: nb.FlaxConvNet2Head(2, [3], [5], 1),
}


@pytest.mark.parametrize("kind", list(HET_ARCHS))
@pytest.mark.parametrize("partial", [False, True])
def test_heteroskedastic_reproduces_network(kind, partial):
    X = data_for(kind)
    det = deterministic(HET_ARCHS[kind](), X, loss="heteroskedastic")
    if partial:
        model = nb.HeteroskedasticPartialBNN(det.model, deterministic_weights=det.state.params,
                                             num_probabilistic_layers=1)
    else:
        model = nb.HeteroskedasticBNN(det.model, pretrained_priors=det.state.params)
    tr = at_prior_mean(model.model, X)
    mean, var = det.predict(X)
    assert jnp.allclose(tr["mu"]["value"], mean, atol=ATOL)
    assert jnp.allclose(tr["sig"]["value"], jnp.sqrt(var), atol=ATOL)


# ----------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("partial", [False, True])
def test_classification_probs_and_likelihood_match_training_loss(partial):
    X = data_for("mlp")
    y = jnp.array([0, 1, 2, 1, 0, 2, 2])
    det = deterministic(ARCHS["mlp"](t=3), X, loss="classification")
    if partial:
        model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                      num_probabilistic_layers=1, num_classes=3)
    else:
        model = nb.BNN(det.model, num_classes=3, pretrained_priors=det.state.params)
    tr = at_prior_mean(model.model, X, y)
    assert jnp.allclose(tr["probs"]["value"], det.predict(X), atol=ATOL)

    _, y_onehot = det.set_data(X, y)
    ce = det.cross_entropy_loss(det.state.params, X, y_onehot, rngs={"dropout": jax.random.PRNGKey(0)})
    nll = -tr["y"]["fn"].log_prob(tr["y"]["value"]).sum()
    assert jnp.allclose(nll, len(y) * ce, rtol=1e-5)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Known bug: FlaxMLP(classification=True) already applies softmax and the "
    "(partial) BNN applies softmax again, so probabilities are squashed towards "
    "uniform (at most e/(1+e) ~ 0.73 for two classes)"))
@pytest.mark.parametrize("partial", [False, True])
def test_classification_flag_does_not_double_softmax(partial):
    X = data_for("mlp")
    det = deterministic(ARCHS["mlp"](t=2, cls=True), X, loss="classification")
    # The same weights in a network without the built-in softmax give the logits
    logits = nb.FlaxMLP([6, 5], 2).apply({"params": det.state.params}, X, enable_dropout=False)
    if partial:
        model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                      num_probabilistic_layers=1, num_classes=2)
    else:
        model = nb.BNN(det.model, num_classes=2, pretrained_priors=det.state.params)
    probs = at_prior_mean(model.model, X)["probs"]["value"]
    expected = jax.nn.softmax(logits, axis=-1)
    assert jnp.allclose(probs, expected, atol=ATOL)
    # and the deterministic network predicts the same probabilities
    assert jnp.allclose(det.predict(X), expected, atol=ATOL)


# ----------------------------------------------------------------------------
# Deterministic training utilities
# ----------------------------------------------------------------------------

def test_swa_average_is_mean_of_collected_weights():
    X = data_for("mlp")
    y = jnp.sin(X.sum(1))
    det = DeterministicNN(ARCHS["mlp"](), X.shape[1:], swa_config={"start_pct": 0.5})
    det.train(X, y, epochs=10)
    assert len(det.params_history) > 1
    expected = jax.tree_util.tree_map(lambda *p: jnp.mean(jnp.stack(p), 0), *det.params_history)
    for a, b in zip(jax.tree_util.tree_leaves(det.state.params), jax.tree_util.tree_leaves(expected)):
        assert jnp.allclose(a, b, atol=1e-6)



def test_pretrained_priors_accept_flat_dict_and_check_shapes():
    """Backward compatibility: a flat {layer: {kernel, bias}} dict still works,
    and a mismatched architecture fails with a clear error."""
    X = data_for("mlp")
    det = deterministic(ARCHS["mlp"](), X)
    flat = {layer: p for module in det.state.params.values() for layer, p in module.items()}
    tr = at_prior_mean(nb.BNN(det.model, pretrained_priors=flat).model, X)
    assert jnp.allclose(tr["mu"]["value"], det.predict(X), atol=ATOL)
    # a tree whose layers are only found by flattening, frozen
    wrapped = flax.core.freeze({"wrapper": det.state.params})
    tr = at_prior_mean(nb.BNN(det.model, pretrained_priors=wrapped).model, X)
    assert jnp.allclose(tr["mu"]["value"], det.predict(X), atol=ATOL)

    other = deterministic(nb.FlaxMLP([4, 5], 1), X)          # different hidden size
    with pytest.raises(ValueError, match="shape"):
        at_prior_mean(nb.BNN(det.model, pretrained_priors=other.state.params).model, X)
    with pytest.raises(KeyError, match="No pretrained value"):
        at_prior_mean(nb.BNN(det.model, pretrained_priors={"Dense9": {}}).model, X)
