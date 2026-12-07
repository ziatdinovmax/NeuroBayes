"""
Benchmark: which weights should a partially Bayesian MLP make stochastic?

Compares layer-level choices (last layer, last two layers) with neuron-level
selection methods at a similar stochastic-parameter budget on 1D toy functions
from neurobayes.utils.genfunc.

Modes
-----
static : fit on 40 noisy points (with a held-out gap in the domain) and evaluate
         RMSE, NLL and 95% coverage on the rest of the domain, overall and in the gap.
al     : active learning by maximum predictive variance; tracks RMSE/NLL vs. step.

Usage
-----
python benchmarks/selection_benchmark.py --mode static --seeds 0 1 2 3 4 --out static.jsonl
python benchmarks/selection_benchmark.py --mode al --seeds 0 1 --out al.jsonl
python benchmarks/selection_benchmark.py --summarize static.jsonl al.jsonl
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import jax

import neurobayes as nb
from neurobayes.flax_nets.deterministic_nn import DeterministicNN
from neurobayes.flax_nets.parameter_selection import select_bayesian_components

HIDDEN = [32, 16, 8]            # Dense0 (1->32), Dense1 (32->16), Dense2 (16->8), Dense3 (8->1)
NOISE_SD = 0.1                  # on standardized targets
GRID = 400
GAP = (0.55, 0.75)              # region with no training data in static mode
SGD_EPOCHS = 1000
NEURON_LAYERS = ["Dense1", "Dense2"]
WEIGHTS_PER_LAYER = 56          # 112 weights + touched biases + 9 (Dense3) ~ 145 = last_two budget
FUNCTIONS = ["piecewise2", "nonstationary1", "nonstationary2"]

CONFIGS = {
    "last_layer": dict(layers=["Dense3"]),
    "last_two": dict(layers=["Dense2", "Dense3"]),
    **{m: dict(layers=["Dense3"], method=m)
       for m in ["magnitude", "gradient", "variance", "clustering", "random"]},
}


def make_problem(name):
    (x0, x1), f = getattr(nb.genfunc, name)()
    X = np.linspace(0, 1, GRID)[:, None]
    y = f(x0 + X[:, 0] * (x1 - x0))
    mu, sd = y.mean(), y.std()
    return X, lambda Xn: (f(x0 + np.asarray(Xn)[:, 0] * (x1 - x0)) - mu) / sd


def train_det(X, y, seed):
    det = DeterministicNN(nb.FlaxMLP(HIDDEN, 1), (1,), collect_gradients=True,
                          init_random_state=seed)
    det.train(X, y, SGD_EPOCHS)
    return det


def stochastic_param_count(samples):
    return int(sum(np.prod(v.shape[1:]) for k, v in samples.items()
                   if k not in ("mu", "sig", "y", "probs") and "$" not in k))


def fit_config(cfg_name, det, X, y, seed, num_warmup, num_samples):
    cfg = CONFIGS[cfg_name]
    prob_neurons = None
    if "method" in cfg:
        prob_neurons = select_bayesian_components(
            det, NEURON_LAYERS, method=cfg["method"],
            num_params_per_layer=WEIGHTS_PER_LAYER, rng_key=seed)
    model = nb.PartialBayesianMLP(det.model, deterministic_weights=det.state.params,
                                  probabilistic_layer_names=cfg["layers"],
                                  probabilistic_neurons=prob_neurons)
    t = time.time()
    model.fit(X, y, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False,
              rng_key=jax.random.PRNGKey(seed))
    extra = model.mcmc.get_extra_fields()
    info = dict(fit_seconds=time.time() - t,
                n_stochastic=stochastic_param_count(model.get_samples()),
                accept_prob=float(np.mean(extra["accept_prob"])),
                divergences=int(np.sum(extra["diverging"])))
    return model, info


def metrics(mean, var, y_true, y_noisy, mask=None):
    mean, var = np.asarray(mean).ravel(), np.asarray(var).ravel()
    if mask is not None:
        mean, var, y_true, y_noisy = mean[mask], var[mask], y_true[mask], y_noisy[mask]
    sd = np.sqrt(var)
    return dict(
        rmse=float(np.sqrt(np.mean((mean - y_true) ** 2))),
        nll=float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (y_noisy - mean) ** 2 / var)),
        coverage95=float(np.mean(np.abs(y_noisy - mean) <= 1.96 * sd)),
        mean_sd=float(np.mean(sd)),
    )


def run_static(seeds, out, num_warmup=500, num_samples=500):
    for fname in FUNCTIONS:
        X_all, f = make_problem(fname)
        for seed in seeds:
            rng = np.random.default_rng(seed)
            y_true = f(X_all)
            y_noisy = y_true + NOISE_SD * rng.standard_normal(GRID)
            in_gap = (X_all[:, 0] >= GAP[0]) & (X_all[:, 0] <= GAP[1])
            train_idx = np.sort(rng.choice(np.flatnonzero(~in_gap), size=40, replace=False))
            test = np.setdiff1d(np.arange(GRID), train_idx)
            X, y = X_all[train_idx], y_noisy[train_idx]
            det = train_det(X, y, seed)
            for cfg_name in CONFIGS:
                model, info = fit_config(cfg_name, det, X, y, seed, num_warmup, num_samples)
                mean, var = model.predict(X_all[test])
                rec = dict(mode="static", function=fname, seed=seed, config=cfg_name, **info,
                           **metrics(mean, var, y_true[test], y_noisy[test]),
                           **{f"gap_{k}": v for k, v in
                              metrics(mean, var, y_true[test], y_noisy[test], in_gap[test]).items()})
                print(json.dumps(rec), file=out, flush=True)
                print(f"{fname:15s} seed={seed} {cfg_name:11s} n={rec['n_stochastic']:3d} "
                      f"nll={rec['nll']:7.3f} gap_nll={rec['gap_nll']:8.3f} cov={rec['coverage95']:.2f} "
                      f"rmse={rec['rmse']:.3f}", flush=True)


def run_al(seeds, out, fname="nonstationary2", n_init=6, steps=15, num_warmup=300, num_samples=300):
    X_all, f = make_problem(fname)
    y_true = f(X_all)
    for seed in seeds:
        noise = NOISE_SD * np.random.default_rng(1000 + seed).standard_normal(GRID)
        y_noisy = y_true + noise
        init = np.random.default_rng(seed).choice(GRID, size=n_init, replace=False)
        for cfg_name in CONFIGS:
            idx = list(init)
            for step in range(steps + 1):
                X, y = X_all[idx], y_noisy[idx]
                det = train_det(X, y, seed)
                model, info = fit_config(cfg_name, det, X, y, seed, num_warmup, num_samples)
                mean, var = model.predict(X_all)
                rec = dict(mode="al", function=fname, seed=seed, config=cfg_name, step=step,
                           n_train=len(idx), **info, **metrics(mean, var, y_true, y_noisy))
                print(json.dumps(rec), file=out, flush=True)
                print(f"AL seed={seed} {cfg_name:11s} step={step:2d} rmse={rec['rmse']:.3f} "
                      f"nll={rec['nll']:7.3f}", flush=True)
                var = np.asarray(var).ravel().copy()
                var[idx] = -np.inf
                idx.append(int(np.argmax(var)))


def summarize(paths):
    recs = [json.loads(line) for p in paths for line in open(p) if line.strip()]
    order = list(CONFIGS)

    def fmt(vals):
        vals = np.asarray(vals, dtype=float)
        se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return f"{vals.mean():.3f} ± {se:.3f}"

    static = [r for r in recs if r["mode"] == "static"]
    if static:
        cols = ["n_stochastic", "nll", "gap_nll", "coverage95", "gap_coverage95", "rmse", "gap_mean_sd"]
        for fname in sorted({r["function"] for r in static}):
            print(f"\n### static: {fname}  (mean ± s.e. over seeds)\n")
            print("| config | " + " | ".join(cols) + " |")
            print("|" + "---|" * (len(cols) + 1))
            for c in order:
                rows = [r for r in static if r["function"] == fname and r["config"] == c]
                if rows:
                    print(f"| {c} | " + " | ".join(fmt([r[k] for r in rows]) for k in cols) + " |")
        print("\n### static: mean rank across functions and seeds (lower = better)\n")
        print("| config | NLL rank | gap NLL rank | |coverage-0.95| rank |")
        print("|---|---|---|---|")
        ranks = defaultdict(lambda: defaultdict(list))
        for key in {(r["function"], r["seed"]) for r in static}:
            group = [r for r in static if (r["function"], r["seed"]) == key]
            for metric, fn in [("nll", lambda r: r["nll"]), ("gap_nll", lambda r: r["gap_nll"]),
                               ("cov", lambda r: abs(r["coverage95"] - 0.95))]:
                for rank, r in enumerate(sorted(group, key=fn), 1):
                    ranks[r["config"]][metric].append(rank)
        for c in order:
            if c in ranks:
                print(f"| {c} | " + " | ".join(f"{np.mean(ranks[c][m]):.2f}" for m in ["nll", "gap_nll", "cov"]) + " |")

    al = [r for r in recs if r["mode"] == "al"]
    if al:
        steps = sorted({r["step"] for r in al})
        shown = [s for s in steps if s % 5 == 0 or s == steps[-1]]
        for metric in ["rmse", "nll"]:
            print(f"\n### active learning ({al[0]['function']}): {metric} vs step (mean over seeds)\n")
            print("| config | " + " | ".join(f"step {s}" for s in shown) + " | area (mean over steps) |")
            print("|" + "---|" * (len(shown) + 2))
            for c in order:
                rows = [r for r in al if r["config"] == c]
                if not rows:
                    continue
                by_step = {s: np.mean([r[metric] for r in rows if r["step"] == s]) for s in steps}
                print(f"| {c} | " + " | ".join(f"{by_step[s]:.3f}" for s in shown)
                      + f" | {np.mean(list(by_step.values())):.3f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["static", "al"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default="selection_benchmark.jsonl")
    p.add_argument("--summarize", nargs="+", metavar="JSONL")
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        with open(args.out, "a") as fh:
            (run_static if args.mode == "static" else run_al)(args.seeds, fh)
