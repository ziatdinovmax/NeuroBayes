"""
Regression tests checking that partially Bayesian models compute the same function
as the deterministic Flax network they are built from, when the stochastic weights
are set to known values.
"""
import sys
import copy

import pytest
import numpy as onp
import jax
import jax.numpy as jnp
from numpyro import handlers

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb


def forward_with(model, X, sub):
    """Run model.model with sample sites substituted and return 'mu'."""
    seeded = handlers.seed(model.model, rng_seed=0)
    trace = handlers.trace(handlers.substitute(seeded, data=sub)).get_trace(X)
    return trace["mu"]["value"]


def nested_set(params, path, fn):
    params = copy.deepcopy(jax.tree_util.tree_map(onp.asarray, params))
    d = params
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = fn(d[path[-1]])
    return params


# ----------------------------------------------------------------------------
# Transformer
# ----------------------------------------------------------------------------

@pytest.fixture
def transformer_setup():
    net = nb.FlaxTransformer(vocab_size=10, d_model=8, nhead=2, num_layers=1,
                             dim_feedforward=16, max_seq_length=6, target_dim=1)
    X = jax.random.randint(jax.random.PRNGKey(0), (5, 6), 0, 10)
    params = net.init(jax.random.PRNGKey(1), X, enable_dropout=False)["params"]
    return net, X, params


def test_transformer_final_layers_match_deterministic(transformer_setup):
    net, X, params = transformer_setup
    expected = net.apply({"params": params}, X, enable_dropout=False)

    model = nb.PartialBayesianTransformer(
        net, deterministic_weights=params,
        probabilistic_layer_names=["FinalDense1", "FinalDense2"])
    sub = {}
    for name in ["FinalDense1", "FinalDense2"]:
        for p in ["kernel", "bias"]:
            sub[f"{name}/{name}.{p}"] = params[name][p]

    assert jnp.allclose(forward_with(model, X, sub), expected, atol=1e-5)


def test_transformer_attention_out_triplet_indexing(transformer_setup):
    net, X, params = transformer_setup
    attn_path = ("TransformerBlock_0", "TransformerAttentionModule_0", "Block0_Attention", "out")
    out = params
    for k in attn_path:
        out = out[k]
    # Flax out kernel is (num_heads, head_dim, features)
    assert out["kernel"].shape == (2, 4, 8)

    h, d, f = 1, 0, 3
    shift = 1.0
    perturbed = nested_set(params, attn_path + ("kernel",), lambda k: _np_add(k, (h, d, f), shift))
    expected = net.apply({"params": perturbed}, X, enable_dropout=False)

    model = nb.PartialBayesianTransformer(
        net, deterministic_weights=params,
        probabilistic_layer_names=["Block0_Attention"],
        probabilistic_neurons={"Block0_Attention": {"out": [(h, d, f)]}})
    sub = {
        "Block0_Attention_out_kernel_prob": out["kernel"][h, d, f][None] + shift,
        "Block0_Attention_out_bias_prob": out["bias"][f][None],
    }
    assert jnp.allclose(forward_with(model, X, sub), expected, atol=1e-5)


def _np_add(a, idx, val):
    a = onp.array(a)
    a[idx] += val
    return a


# ----------------------------------------------------------------------------
# ConvNet (neuron-level Bayesian conv layers)
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("input_dim, spatial", [(1, (7,)), (2, (7, 7)), (1, (8,)), (2, (8, 8)), (3, (5, 5, 5))])
def test_partial_conv_matches_deterministic(input_dim, spatial):
    net = nb.FlaxConvNet(input_dim=input_dim, conv_layers=[3, 4], fc_layers=[5], target_dim=1)
    X = jax.random.normal(jax.random.PRNGKey(0), (4, *spatial, 2))
    params = net.init(jax.random.PRNGKey(1), X)["params"]
    conv1 = params["ConvLayerModule_1"]["Conv1"]
    pairs = [(0, 1), (2, 3)]
    shift = 0.5

    def perturb(k):
        k = onp.array(k)
        for ic, oc in pairs:
            k[..., ic, oc] += shift
        return k

    perturbed = nested_set(params, ("ConvLayerModule_1", "Conv1", "kernel"), perturb)
    expected = net.apply({"params": perturbed}, X, enable_dropout=False)

    model = nb.PartialBayesianConvNet(
        net, deterministic_weights=params,
        probabilistic_layer_names=["Conv1", "Dense1"],
        probabilistic_neurons={"Conv1": pairs})

    in_idx = jnp.array([p[0] for p in pairs])
    out_idx = jnp.array([p[1] for p in pairs])
    sub = {"Conv1_bias_prob": conv1["bias"][out_idx]}
    for pos in onp.ndindex(*conv1["kernel"].shape[:-2]):
        pos_str = "_".join(str(p) for p in pos)
        sub[f"Conv1_kernel_prob_{pos_str}"] = conv1["kernel"][pos + (in_idx, out_idx)] + shift
    dense1 = params["FlaxMLP_0"]["MLPLayerModule_1"]["Dense1"]
    sub["Dense1/Dense1.kernel"] = dense1["kernel"]
    sub["Dense1/Dense1.bias"] = dense1["bias"]

    assert jnp.allclose(forward_with(model, X, sub), expected, atol=1e-5)
