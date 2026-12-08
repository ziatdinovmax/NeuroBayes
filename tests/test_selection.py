import importlib.util
import sys

import pytest
import jax
import jax.numpy as jnp
from numpyro import handlers

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.flax_nets.deterministic_nn import DeterministicNN
from neurobayes.flax_nets.parameter_selection import (
    select_bayesian_components, assign_probabilistic_neurons)

needs_sklearn = pytest.mark.skipif(importlib.util.find_spec("sklearn") is None,
                                   reason="the clustering method needs scikit-learn")
CLUSTERING = pytest.param("clustering", marks=needs_sklearn)
METHODS = ["magnitude", "gradient", "variance", CLUSTERING, "random"]
SWA = {'schedule': 'constant', 'start_pct': 0.5}


def sample_sites(model, X):
    tr = handlers.trace(handlers.seed(model.model, 0)).get_trace(X)
    return {k: v["value"].shape for k, v in tr.items()
            if v["type"] == "sample" and not v.get("is_observed") and k not in ("sig", "y")}


@pytest.fixture(scope="module")
def mlp_det():
    X = jnp.linspace(-1, 1, 24)[:, None]
    y = jnp.sin(3 * X[:, 0])
    det = DeterministicNN(nb.FlaxMLP([8, 6], 1), (1,), collect_gradients=True, swa_config=SWA)
    det.train(X, y, epochs=20)
    return det, X, y


@pytest.fixture(scope="module")
def conv_det():
    X = jax.random.normal(jax.random.PRNGKey(0), (8, 8, 8, 1))
    y = X.mean(axis=(1, 2, 3))
    net = nb.FlaxConvNet(input_dim=2, conv_layers=[4, 6], fc_layers=[4], target_dim=1)
    det = DeterministicNN(net, X.shape[1:], collect_gradients=True, swa_config=SWA)
    det.train(X, y, epochs=10)
    return det


@pytest.fixture(scope="module")
def transformer_det():
    X = jax.random.randint(jax.random.PRNGKey(0), (8, 6), 0, 10)
    y = jnp.mean(X, axis=1).astype(jnp.float32)
    net = nb.FlaxTransformer(vocab_size=10, d_model=8, nhead=2, num_layers=1,
                             dim_feedforward=16, max_seq_length=6)
    det = DeterministicNN(net, X.shape[1:], collect_gradients=True, swa_config=SWA)
    det.train(X, y, epochs=10)
    return det


# ----------------------------------------------------------------------------
# Exact, unique, reproducible selections
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 5, 13])
def test_dense_selection_exact_and_unique(mlp_det, method, k):
    det, _, _ = mlp_det
    sel = select_bayesian_components(det, ["Dense1"], method=method, num_pairs_per_layer=k)
    pairs = sel["Dense1"]
    assert len(pairs) == k
    assert len(set(pairs)) == k
    assert all(0 <= i < 8 and 0 <= j < 6 for i, j in pairs)


@pytest.mark.parametrize("method", METHODS)
def test_conv_selection_exact_and_unique(conv_det, method):
    sel = select_bayesian_components(conv_det, ["Conv1"], method=method, num_pairs_per_layer=7)
    pairs = sel["Conv1"]
    assert len(pairs) == 7 and len(set(pairs)) == 7
    assert all(0 <= i < 4 and 0 <= j < 6 for i, j in pairs)


@pytest.mark.parametrize("method", METHODS)
def test_attention_and_embedding_selection(transformer_det, method):
    sel = select_bayesian_components(transformer_det, ["Block0_Attention", "TokenEmbed"],
                                     method=method, num_pairs_per_layer=10)
    attn = sel["Block0_Attention"]
    assert sum(len(v) for v in attn.values()) == 10          # total budget honoured
    assert all(len(set(v)) == len(v) for v in attn.values())
    assert len(sel["TokenEmbed"]) == 10 and len(set(sel["TokenEmbed"])) == 10


@needs_sklearn
def test_clustering_with_fewer_pairs_than_clusters(mlp_det):
    det, _, _ = mlp_det
    sel = select_bayesian_components(det, ["Dense1"], method="clustering",
                                     num_pairs_per_layer=3, n_clusters=10)
    assert len(sel["Dense1"]) == 3


@pytest.mark.parametrize("method", ["random", CLUSTERING])
def test_selection_is_reproducible(mlp_det, method):
    det, _, _ = mlp_det
    run = lambda key: select_bayesian_components(det, ["Dense1"], method=method,
                                                 num_pairs_per_layer=6, rng_key=key)["Dense1"]
    assert run(jax.random.PRNGKey(1)) == run(jax.random.PRNGKey(1))
    assert run(3) == run(3)
    assert run(None) == run(None)
    assert run(jax.random.PRNGKey(1)) != run(jax.random.PRNGKey(2))


# ----------------------------------------------------------------------------
# Budgets in parameters
# ----------------------------------------------------------------------------

def test_num_params_per_layer_counts_conv_weights(conv_det):
    # 3x3 kernel: one channel pair = 9 weights
    sel = select_bayesian_components(conv_det, ["Conv1", "Dense0"], method="magnitude",
                                     num_params_per_layer=18)
    assert len(sel["Conv1"]) == 2
    assert len(sel["Dense0"]) == 18
    with pytest.warns(UserWarning, match="9 weights"):
        sel = select_bayesian_components(conv_det, ["Conv1"], method="magnitude",
                                         num_params_per_layer=20)
    assert len(sel["Conv1"]) == 2
    with pytest.raises(ValueError, match="smaller than one selectable unit"):
        select_bayesian_components(conv_det, ["Conv1"], method="magnitude", num_params_per_layer=5)


# ----------------------------------------------------------------------------
# Errors instead of silent fallbacks
# ----------------------------------------------------------------------------

def test_selection_errors(mlp_det, transformer_det):
    det, _, _ = mlp_det
    with pytest.raises(ValueError, match="not found"):
        select_bayesian_components(det, ["Dense9"], method="magnitude", num_pairs_per_layer=2)
    with pytest.raises(ValueError, match="Cannot select"):
        select_bayesian_components(det, ["Dense1"], method="magnitude", num_pairs_per_layer=49)
    with pytest.raises(ValueError, match="either"):
        select_bayesian_components(det, ["Dense1"], num_pairs_per_layer=2, num_params_per_layer=2)
    with pytest.raises(ValueError, match="threshold"):
        select_bayesian_components(det, ["Dense1"], method="random", threshold=0.1)
    with pytest.raises(ValueError, match="cannot be partially Bayesian"):
        select_bayesian_components(transformer_det, ["Block0_LayerNorm1"], method="magnitude",
                                   num_pairs_per_layer=2)
    no_grads = DeterministicNN(nb.FlaxMLP([4], 1), (1,))
    with pytest.raises(ValueError, match="collect_gradients"):
        select_bayesian_components(no_grads, ["Dense0"], method="gradient", num_pairs_per_layer=2)


# ----------------------------------------------------------------------------
# Model plumbing
# ----------------------------------------------------------------------------

def test_selected_layer_becomes_probabilistic(mlp_det):
    det, X, _ = mlp_det
    model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                  probabilistic_layer_names=["Dense2"],
                                  probabilistic_neurons={"Dense0": [(0, 1), (0, 2)]})
    sites = sample_sites(model, X)
    assert "Dense0_kernel_prob" in sites
    assert any(k.startswith("Dense2") for k in sites)


def test_fit_selection_on_non_probabilistic_layer(mlp_det):
    _, X, y = mlp_det
    model = nb.PartialBayesianMLP(nb.FlaxMLP([8, 6], 1), probabilistic_layer_names=["Dense2"])
    model.fit(X, y, num_warmup=5, num_samples=5, sgd_epochs=20, progress_bar=False,
              select_neurons_config={'method': 'random', 'layer_names': ['Dense0'],
                                     'num_pairs_per_layer': 3})
    cfg = {c['layer_name']: c for c in model.layer_configs}
    assert cfg['Dense0']['is_probabilistic'] and len(cfg['Dense0']['probabilistic_neurons']) == 3
    assert "Dense0_kernel_prob" in model.get_samples()


def test_select_config_with_pretrained_weights_warns(mlp_det):
    det, X, y = mlp_det
    model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                  probabilistic_layer_names=["Dense2"])
    with pytest.warns(UserWarning, match="select_neurons_config is ignored"):
        model.fit(X, y, num_warmup=2, num_samples=2, progress_bar=False,
                  select_neurons_config={'method': 'magnitude', 'layer_names': ['Dense1'],
                                         'num_pairs_per_layer': 2})


def test_assign_probabilistic_neurons_validation():
    configs = [{'layer_name': 'Dense0', 'is_probabilistic': False},
               {'layer_name': 'Dense1', 'is_probabilistic': True}]
    with pytest.raises(ValueError, match="unknown layers"):
        assign_probabilistic_neurons(configs, {'Dense7': [(0, 0)]})
    with pytest.raises(ValueError, match="Empty selection"):
        assign_probabilistic_neurons(configs, {'Dense0': []})
    with pytest.warns(UserWarning, match="duplicate"):
        assign_probabilistic_neurons(configs, {'Dense0': [(0, 1), (0, 1), (2, 1)]})
    assert configs[0]['probabilistic_neurons'] == [(0, 1), (2, 1)]
    assert configs[0]['is_probabilistic']
    assert configs[1]['probabilistic_neurons'] is None


def test_one_bias_per_touched_output(mlp_det):
    det, X, _ = mlp_det
    pairs = [(0, 1), (2, 1), (3, 4)]   # outputs 1 and 4
    model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                  probabilistic_layer_names=["Dense2"],
                                  probabilistic_neurons={"Dense1": pairs})
    sites = sample_sites(model, X)
    assert sites["Dense1_kernel_prob"] == (3,)
    assert sites["Dense1_bias_prob"] == (2,)


# ----------------------------------------------------------------------------
# Review follow-ups
# ----------------------------------------------------------------------------

def test_layer_from_earlier_selection_does_not_become_fully_bayesian(mlp_det):
    _, X, y = mlp_det
    model = nb.PartialBayesianMLP(nb.FlaxMLP([8, 6], 1), probabilistic_layer_names=["Dense2"],
                                  probabilistic_neurons={"Dense0": [(0, 1)]})
    model.fit(X, y, num_warmup=5, num_samples=5, sgd_epochs=20, progress_bar=False,
              select_neurons_config={'method': 'random', 'layer_names': ['Dense1'],
                                     'num_pairs_per_layer': 3})
    cfg = {c['layer_name']: c for c in model.layer_configs}
    assert not cfg['Dense0']['is_probabilistic']        # back to its architecture status
    assert cfg['Dense1']['is_probabilistic'] and cfg['Dense2']['is_probabilistic']
    assert not any(k.startswith("Dense0") for k in model.get_samples())


def test_threshold_can_empty_some_attention_components(transformer_det):
    from neurobayes.flax_nets.parameter_selection import ATTENTION_COMPONENTS
    attn = transformer_det.get_params()["TransformerBlock_0"]["TransformerAttentionModule_0"]["Block0_Attention"]
    max_abs = {c: float(jnp.abs(attn[c]["kernel"]).max()) for c in ATTENTION_COMPONENTS}
    threshold = min(max_abs.values())                     # empties at least one component
    sel = select_bayesian_components(transformer_det, ["Block0_Attention"], method="magnitude",
                                     num_pairs_per_layer=40, threshold=threshold)["Block0_Attention"]
    assert 0 < len(sel) < 4 and all(sel.values())
    configs = [{'layer_name': 'Block0_Attention', 'is_probabilistic': False}]
    assign_probabilistic_neurons(configs, {"Block0_Attention": {**sel, "query": []}})
    assert "query" not in configs[0]['probabilistic_neurons']
    with pytest.raises(ValueError, match="above threshold"):
        select_bayesian_components(transformer_det, ["Block0_Attention"], method="magnitude",
                                   num_pairs_per_layer=40, threshold=1e9)


def test_threshold_leaving_dense_layer_empty_raises(mlp_det):
    det, _, _ = mlp_det
    with pytest.raises(ValueError, match="above threshold"):
        select_bayesian_components(det, ["Dense1"], method="magnitude",
                                   num_pairs_per_layer=5, threshold=1e9)


def test_variance_without_snapshots_explains_why():
    X = jnp.linspace(-1, 1, 10)[:, None]
    det = DeterministicNN(nb.FlaxMLP([4], 1), (1,))
    det.train(X, X[:, 0], epochs=5)                         # too short for default SWA collection
    with pytest.raises(ValueError, match="swa_config"):
        select_bayesian_components(det, ["Dense0"], method="variance", num_pairs_per_layer=2)


def test_second_fit_warning_wording(mlp_det):
    _, X, y = mlp_det
    model = nb.PartialBayesianMLP(nb.FlaxMLP([8, 6], 1), probabilistic_layer_names=["Dense2"])
    model.fit(X, y, num_warmup=2, num_samples=2, sgd_epochs=5, progress_bar=False)
    with pytest.warns(UserWarning, match="previous fit"):
        model.fit(X, y, num_warmup=2, num_samples=2, progress_bar=False,
                  select_neurons_config={'method': 'magnitude', 'layer_names': ['Dense1'],
                                         'num_pairs_per_layer': 2})
