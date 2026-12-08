"""
Benchmark tasks with known ground truth.

Every task returns a dict with training data, test inputs, the noise-free truth
and noisy observations at the test inputs, and a mask of test points inside a
region held out from training (a "gap", where predictive uncertainty matters).
Tasks only use NumPy and neurobayes.utils.genfunc, which has been stable for a
long time, so the same task definitions can be run against old and new refs.
"""
import os
from typing import Callable, Dict

import numpy as np

NOISE_SD = 0.1  # on standardized targets
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _finish(X_all, y_true, in_gap, n_train, seed, add_noise=True, standardize=False):
    """Split into training points (outside the gap) and test points. For real
    data (add_noise=False) the measured values serve as both truth and observations.
    standardize=True rescales targets to zero mean and unit sd of the training
    points (test points are not used, as in real use)."""
    rng = np.random.default_rng(seed)
    y_noisy = y_true + NOISE_SD * rng.standard_normal(len(y_true)) if add_noise else y_true
    train = np.sort(rng.choice(np.flatnonzero(~in_gap), size=n_train, replace=False))
    test = np.setdiff1d(np.arange(len(y_true)), train)
    if standardize:
        mean, sd = y_noisy[train].mean(), y_noisy[train].std()
        y_true, y_noisy = (y_true - mean) / sd, (y_noisy - mean) / sd
    return dict(X_train=X_all[train], y_train=y_noisy[train], X_test=X_all[test],
                y_test_true=y_true[test], y_test_noisy=y_noisy[test], gap=in_gap[test])


def _genfunc_1d(name: str, n_train: int = 40, grid: int = 400, gap=(0.55, 0.75)) -> Callable:
    def make(seed: int) -> Dict[str, np.ndarray]:
        from neurobayes.utils import genfunc
        (x0, x1), f = getattr(genfunc, name)()
        X = np.linspace(0, 1, grid)[:, None]
        y = f(x0 + X[:, 0] * (x1 - x0))
        y = (y - y.mean()) / y.std()
        in_gap = (X[:, 0] >= gap[0]) & (X[:, 0] <= gap[1])
        return _finish(X, y, in_gap, n_train, seed)
    return make


def _phases2d(n_train: int = 150, grid: int = 40) -> Callable:
    def make(seed: int) -> Dict[str, np.ndarray]:
        from neurobayes.utils import genfunc
        X, f = genfunc.phases2d(grid_density=grid)
        y = f(np.arange(len(X)))
        y = (y - y.mean()) / y.std()
        X = (X - X.min(0)) / (X.max(0) - X.min(0))
        # hold out a disc that straddles the phase boundary
        in_gap = np.hypot(X[:, 0] - 0.62, X[:, 1] - 0.55) < 0.15
        return _finish(X, y, in_gap, n_train, seed)
    return make


def _plasmonic(inputs: str, n_train: int, gap_cols=(45, 56)) -> Callable:
    """Plasmonic nanoparticle STEM-EELS (see data/make_plasmonic.py). Target: the
    prominence of the first plasmon peak at each pixel. Inputs: pixel coordinates
    ('map') or the 12x12 HAADF patch around the pixel ('patch'). A vertical band
    of the scan is held out, like the column split in the original notebooks."""
    def make(seed: int) -> Dict[str, np.ndarray]:
        d = np.load(os.path.join(DATA_DIR, "plasmonic_eels.npz"))
        coords = d["coords"].astype(np.int64)
        h, w = d["image_shape"]
        y = d["prominence"].astype(np.float64)
        in_gap = (coords[:, 1] >= gap_cols[0]) & (coords[:, 1] < gap_cols[1])
        if inputs == "map":
            X = coords / np.array([h - 1, w - 1], np.float64)
        else:
            X = d["patches"].astype(np.float32)[..., None]
        return _finish(X, y, in_gap, n_train, seed, add_noise=False, standardize=True)
    return make


TASKS = {
    "piecewise2": _genfunc_1d("piecewise2"),
    "nonstationary1": _genfunc_1d("nonstationary1"),
    "nonstationary2": _genfunc_1d("nonstationary2"),
    "phases2d": _phases2d(),
    "plasmonic_map": _plasmonic("map", n_train=200),
    "plasmonic_patch": _plasmonic("patch", n_train=300),
}

# Input type of each task; runner.py runs each task only with configs that accept it
TASK_INPUTS = {name: "image2d" if name == "plasmonic_patch" else "vector" for name in TASKS}
