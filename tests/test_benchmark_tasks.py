"""Benchmark tasks are well formed and reproducible (fast; no model fitting)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
from tasks import TASKS, TASK_INPUTS, DATA_DIR  # noqa: E402


@pytest.mark.parametrize("name", list(TASKS))
def test_task_is_well_formed_and_reproducible(name):
    d = TASKS[name](0)
    n_train, n_test = len(d["X_train"]), len(d["X_test"])
    assert n_train > 0 and n_test > 0
    assert len(d["y_train"]) == n_train
    assert len(d["y_test_true"]) == len(d["y_test_noisy"]) == len(d["gap"]) == n_test
    assert d["gap"].any() and not d["gap"].all()
    assert d["X_train"].shape[1:] == d["X_test"].shape[1:]
    assert (d["X_train"].ndim == 2) == (TASK_INPUTS[name] == "vector")
    for k in ("X_train", "y_train", "X_test", "y_test_true", "y_test_noisy"):
        assert np.all(np.isfinite(d[k])), k

    again = TASKS[name](0)
    assert all(np.array_equal(d[k], again[k]) for k in d)
    other = TASKS[name](1)
    assert not np.array_equal(d["X_train"], other["X_train"])


def test_plasmonic_data_matches_published_notebook():
    d = np.load(os.path.join(DATA_DIR, "plasmonic_eels.npz"))
    assert d["patches"].shape == (3264, 12, 12)
    assert len(d["prominence"]) == len(d["coords"]) == 3264
    # atomai_dkl_plasmons.ipynb prints prominence 0.7151 for the second spectrum
    assert np.isclose(d["prominence"][1], 0.7151, atol=1e-4)
    assert d["peak_energy"].min() > 0.3 and d["peak_energy"].max() < 0.6     # eV, plasmon range


@pytest.mark.parametrize("name", ["plasmonic_map", "plasmonic_patch"])
def test_real_data_standardized_with_training_points(name):
    d = TASKS[name](0)
    assert np.isclose(d["y_train"].mean(), 0, atol=1e-12)
    assert np.isclose(d["y_train"].std(), 1)
    assert not np.isclose(np.concatenate([d["y_train"], d["y_test_true"]]).mean(), 0, atol=1e-3)


def test_training_points_avoid_the_gap():
    d = TASKS["plasmonic_map"](0)
    gap_cols = (45, 56)
    cols = d["X_train"][:, 1] * (75 - 1)
    assert not np.any((cols >= gap_cols[0] - 1e-9) & (cols < gap_cols[1]))


def test_runner_configs_work_on_refs_without_num_bayesian_layers():
    """A/B runs against refs from before num_bayesian_layers get the equivalent
    num_probabilistic_layers (N = K - 1 for MLPs and ConvNets)."""
    from types import SimpleNamespace
    import runner

    class OldPartialBNN:
        def __init__(self, net, num_probabilistic_layers=None, probabilistic_layer_names=None):
            pass

    old = SimpleNamespace(PartialBNN=OldPartialBNN)
    assert runner.init_kwargs(old, runner.CONFIGS["pbnn_bayes2"]) == {"num_probabilistic_layers": 1}
    assert runner.init_kwargs(old, runner.CONFIGS["pbnn_bayes3"]) == {"num_probabilistic_layers": 2}
    import neurobayes as nb
    assert runner.init_kwargs(nb, runner.CONFIGS["pbnn_bayes2"]) == {"num_bayesian_layers": 2}
