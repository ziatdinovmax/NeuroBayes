import sys
import warnings

import pytest
import jax
import jax.numpy as jnp

sys.path.insert(0, "../neurobayes/")

import neurobayes as nb
from neurobayes.utils.diagnostics import MCMCDiagnostics, layer_of_site


@pytest.mark.parametrize("site, layer", [
    ("nn/MLPLayerModule_0.Dense0.kernel", "Dense0"),
    ("nn/FlaxMLP_0.MLPLayerModule_1.Dense1.bias", "Dense1"),
    ("nn/ConvLayerModule_0.Conv0.kernel", "Conv0"),
    ("nn/TransformerBlock_0.TransformerAttentionModule_0.Block0_Attention.query.kernel", "Block0_Attention"),
    ("nn/TransformerBlock_0.LayerNormModule_0.Block0_LayerNorm1.scale", "Block0_LayerNorm1"),
    ("nn/EmbedModule_0.TokenEmbed.embedding", "TokenEmbed"),
    ("Dense2/Dense2.kernel", "Dense2"),
    ("Block0_Attention/Block0_Attention.out.bias", "Block0_Attention"),
    ("Dense1_kernel_prob", "Dense1"),
    ("Dense1_bias_prob", "Dense1"),
    ("Conv1_kernel_prob_0_2", "Conv1"),
    ("Conv1_kernel_prob_4", "Conv1"),
    ("Block0_Attention_query_kernel_prob", "Block0_Attention"),
    ("Block0_Attention_out_bias_prob", "Block0_Attention"),
    ("TokenEmbed_embedding_prob", "TokenEmbed"),
    ("Block0_MLP_dense1_kernel_prob", "Block0_MLP_dense1"),
    ("sig", None),
    ("mu", None),
    ("nn$params", None),
])
def test_layer_of_site(site, layer):
    assert layer_of_site(site) == layer


@pytest.fixture(scope="module")
def data():
    X = jnp.linspace(-1, 1, 16)[:, None]
    return X, jnp.sin(3 * X[:, 0])


def test_bnn_run_diagnostics_returns_results_with_neff(data):
    X, y = data
    model = nb.BNN(nb.FlaxMLP([4], 1))
    model.fit(X, y, num_warmup=200, num_samples=100, progress_bar=False, run_diagnostics=True,
              rng_key=jax.random.PRNGKey(0))
    res = model.diagnostic_results
    assert res is not None
    assert set(res["by_layer"]) == {"Dense0", "Dense1"}
    assert res["overall"]["total_params"] == (4 + 4) + (4 + 1)
    for stats in [res["overall"], *res["by_layer"].values()]:
        assert {"rhat_mean", "rhat_max", "neff_mean", "neff_min", "percent_low_neff"} <= set(stats)
        assert stats["neff_min"] >= 0 and jnp.isfinite(stats["neff_mean"])


def test_stuck_chain_is_flagged_without_hiding_other_weights():
    stuck = jnp.ones((1, 50, 3))          # sampler never moved
    moving = jax.random.normal(jax.random.PRNGKey(1), (1, 50, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")    # no divide-by-zero RuntimeWarning
        res = MCMCDiagnostics().analyze_samples(
            {"Dense0_kernel_prob": stuck, "Dense0_bias_prob": moving})
    overall = res["overall"]
    assert overall["num_stuck"] == 3 and overall["total_params"] == 5
    assert overall["neff_min"] == 0.0
    assert overall["percent_bad"] >= 60.0                  # the 3 stuck weights count as bad
    assert jnp.isfinite(overall["rhat_mean"]) and jnp.isfinite(overall["rhat_max"])
    assert res["by_layer"]["Dense0"]["num_stuck"] == 3
    assert any(p["param"] == "Dense0_kernel_prob" for p in res["worst_params"])


def test_partial_bnn_sites_grouped_by_layer(data):
    X, y = data
    det = nb.DeterministicNN(nb.FlaxMLP([6, 4], 1), (1,))
    det.train(X, y, epochs=20)
    model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                  probabilistic_layer_names=["Dense1", "Dense2"],
                                  probabilistic_neurons={"Dense1": [(0, 1), (2, 1), (3, 3)]})
    model.fit(X, y, num_warmup=20, num_samples=40, progress_bar=False)
    res = MCMCDiagnostics().analyze_samples(model.get_samples(chain_dim=True))
    assert set(res["by_layer"]) == {"Dense1", "Dense2"}
    # 3 kernel weights + their biases: 3 (one per pair) or 2 (one per touched output,
    # once biases are deduplicated); kernel and bias sites are counted under one layer
    assert res["by_layer"]["Dense1"]["num_params"] in (5, 6)
    assert res["by_layer"]["Dense2"]["num_params"] == 4 + 1


def test_flags_low_neff():
    key = jax.random.PRNGKey(0)
    # one chain of a strongly autocorrelated random walk -> low N_eff
    walk = jnp.cumsum(jax.random.normal(key, (1, 400, 3)), axis=1)
    diag = MCMCDiagnostics(threshold_neff=50)
    res = diag.analyze_samples({"Dense0_kernel_prob": walk})
    assert res["overall"]["percent_low_neff"] == 100.0
    assert res["worst_params"][0]["param"] == "Dense0_kernel_prob"


def test_no_weight_sites_raises():
    with pytest.raises(ValueError, match="No network weights"):
        MCMCDiagnostics().analyze_samples({"sig": jnp.ones((1, 10))})
