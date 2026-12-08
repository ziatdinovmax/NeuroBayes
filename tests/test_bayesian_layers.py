"""
num_bayesian_layers=K makes the last K trainable layers Bayesian, counting the
output layer, for every architecture; num_probabilistic_layers keeps its old
(architecture-dependent) meaning but warns and names the equivalent.
"""
import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro import handlers

import neurobayes as nb
from neurobayes.flax_nets import extract_configs, trainable_layers, bayesian_layer_names


def _transformer():
    return nb.FlaxTransformer(vocab_size=5, d_model=8, nhead=2, num_layers=1,
                              dim_feedforward=16, max_seq_length=6)


# name: (model class, network, input batch)
CASES = {
    "mlp": (nb.PartialBNN, lambda: nb.FlaxMLP([4, 3], 1), np.ones((5, 2), np.float32)),
    "conv": (nb.PartialBNN, lambda: nb.FlaxConvNet(1, [3], [5], 1), np.ones((5, 8, 1), np.float32)),
    "mlp2head": (nb.HeteroskedasticPartialBNN, lambda: nb.FlaxMLP2Head([4, 3], 1),
                 np.ones((5, 2), np.float32)),
    "conv2head": (nb.HeteroskedasticPartialBNN, lambda: nb.FlaxConvNet2Head(1, [3], [5], 1),
                  np.ones((5, 8, 1), np.float32)),
    "transformer": (nb.PartialBNN, _transformer, np.ones((5, 6), np.int32)),
}

LAYERS = {
    "mlp": [["Dense0"], ["Dense1"], ["Dense2"]],
    "conv": [["Conv0"], ["Dense0"], ["Dense1"]],
    "mlp2head": [["Dense0"], ["Dense1"], ["MeanHead", "VarianceHead"]],
    "conv2head": [["Conv0"], ["Dense0"], ["MeanHead", "VarianceHead"]],
    # LayerNorms are not counted
    "transformer": [["TokenEmbed"], ["PosEmbed"], ["Block0_Attention"], ["Block0_MLP_dense1"],
                    ["Block0_MLP_dense2"], ["FinalDense1"], ["FinalDense2"]],
}


def sampled_layers(cls, net, X, **kw):
    """Layers that have latent sample sites in the model's trace."""
    params = net.init(jax.random.PRNGKey(0), X[:1])["params"]
    model = cls(net, deterministic_weights=params, **kw)
    model = getattr(model, "_model", model)
    tr = handlers.trace(handlers.seed(model.model, 0)).get_trace(jnp.asarray(X))
    return {k.split("/")[0] for k, v in tr.items() if v["type"] == "sample" and "/" in k}


@pytest.mark.parametrize("name", list(CASES))
def test_trainable_layers(name):
    assert trainable_layers(CASES[name][1]()) == LAYERS[name]


@pytest.mark.parametrize("name", list(CASES))
def test_num_bayesian_layers_selects_last_k_layers(name):
    cls, make, X = CASES[name]
    net = make()
    for k in range(1, len(LAYERS[name]) + 1):
        expected = {n for layer in LAYERS[name][-k:] for n in layer}
        configs = extract_configs(net, num_bayesian_layers=k)
        assert {c["layer_name"] for c in configs if c["is_probabilistic"]} == expected
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # the new argument never warns
            assert sampled_layers(cls, net, X, num_bayesian_layers=k) == expected


@pytest.mark.parametrize("bad", [0, -1, 4, 1.0, True, "1", np.float64(2.0), np.int64(4)])
def test_invalid_num_bayesian_layers(bad):
    with pytest.raises(ValueError, match="num_bayesian_layers must be"):
        bayesian_layer_names(nb.FlaxMLP([4, 3], 1), bad)


@pytest.mark.parametrize("k", [np.int64(2), np.int32(2)])
def test_numpy_integers_are_accepted(k):
    net = nb.FlaxMLP([4, 3], 1)
    assert bayesian_layer_names(net, k) == bayesian_layer_names(net, 2)


def test_exactly_one_selector():
    net = nb.FlaxMLP([4, 3], 1)
    with pytest.raises(ValueError, match="exactly one"):
        nb.PartialBNN(net, num_bayesian_layers=1, probabilistic_layer_names=["Dense2"])
    with pytest.raises(ValueError, match="exactly one"):
        nb.PartialBNN(net, num_bayesian_layers=1, num_probabilistic_layers=0)
    with pytest.raises(ValueError, match="exactly one"):
        nb.PartialBNN(net)


# Old meaning, which must not change: (case, num_probabilistic_layers, Bayesian layers, equivalent)
LEGACY = [
    ("mlp", 0, {"Dense2"}, "num_bayesian_layers=1"),
    ("mlp", 1, {"Dense1", "Dense2"}, "num_bayesian_layers=2"),
    ("conv", 1, {"Dense0", "Dense1"}, "num_bayesian_layers=2"),
    ("conv", 2, {"Conv0", "Dense0", "Dense1"}, "num_bayesian_layers=3"),
    ("mlp2head", 1, {"Dense1", "MeanHead", "VarianceHead"}, "num_bayesian_layers=2"),
    ("conv2head", 0, {"MeanHead", "VarianceHead"}, "num_bayesian_layers=1"),
    ("transformer", 0, set(), "probabilistic_layer_names=[]"),
    ("transformer", 1, {"FinalDense2"}, "num_bayesian_layers=1"),
    ("transformer", 2, {"FinalDense1", "FinalDense2"}, "num_bayesian_layers=2"),
    ("transformer", 3, {"Block0_LayerNorm2", "FinalDense1", "FinalDense2"},
     "probabilistic_layer_names=['Block0_LayerNorm2', 'FinalDense1', 'FinalDense2']"),
]


@pytest.mark.parametrize("name, n, expected, equivalent", LEGACY)
def test_num_probabilistic_layers_unchanged_and_deprecated(name, n, expected, equivalent):
    net = CASES[name][1]()
    with pytest.warns(FutureWarning, match="num_probabilistic_layers is deprecated") as record:
        configs = extract_configs(net, None, n)
    assert {c["layer_name"] for c in configs if c["is_probabilistic"]} == expected
    assert f"use {equivalent} for the same model" in str(record[0].message)


def test_deprecation_warning_points_at_caller():
    with pytest.warns(FutureWarning) as record:
        nb.PartialBayesianMLP(nb.FlaxMLP([4, 3], 1), num_probabilistic_layers=1)
    assert os.path.samefile(record[0].filename, __file__)
    # through the PartialBNN wrapper and the lower-level function too
    with pytest.warns(FutureWarning) as record:
        nb.PartialBNN(nb.FlaxMLP([4, 3], 1), num_probabilistic_layers=1)
    assert os.path.samefile(record[0].filename, __file__)
    with pytest.warns(FutureWarning) as record:
        extract_configs(nb.FlaxMLP([4, 3], 1), num_probabilistic_layers=1)
    assert os.path.samefile(record[0].filename, __file__)
