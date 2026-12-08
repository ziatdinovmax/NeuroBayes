"""
Benchmark tasks with known ground truth.

Every task returns a dict with training data, test inputs, the noise-free truth
and noisy observations at the test inputs, and a mask of test points inside a
region held out from training (a "gap", where predictive uncertainty matters).
Tasks only use NumPy and neurobayes.utils.genfunc, which has been stable for a
long time, so the same task definitions can be run against old and new refs.
"""
from typing import Callable, Dict

import numpy as np

NOISE_SD = 0.1  # on standardized targets


def _finish(X_all, y_true, in_gap, n_train, seed):
    rng = np.random.default_rng(seed)
    y_noisy = y_true + NOISE_SD * rng.standard_normal(len(y_true))
    train = np.sort(rng.choice(np.flatnonzero(~in_gap), size=n_train, replace=False))
    test = np.setdiff1d(np.arange(len(y_true)), train)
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


TASKS = {
    "piecewise2": _genfunc_1d("piecewise2"),
    "nonstationary1": _genfunc_1d("nonstationary1"),
    "nonstationary2": _genfunc_1d("nonstationary2"),
    "phases2d": _phases2d(),
}
