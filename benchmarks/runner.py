"""
Run benchmark tasks x model configs x seeds with whatever `neurobayes` is first
on the import path, writing one JSON line per run.

ab.py runs this script once per git ref, with PYTHONPATH pointing at a worktree
of that ref, so both sides use identical task definitions, configs and seeds.
Configs only use API that has existed for a long time (BNN, PartialBNN,
fit/predict) so older refs can be benchmarked too; on refs from before
num_bayesian_layers, the equivalent num_probabilistic_layers is passed instead.

    python benchmarks/runner.py --out results.jsonl --seeds 0 1 2
"""
import argparse
import inspect
import json
import os
import platform
import subprocess
import sys
import time
import traceback

# Silence the progress bars of SGD pre-training (tqdm >= 4.66 reads this when it is
# imported, so it must be set before neurobayes is). Results are logged below instead.
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import TASKS, TASK_INPUTS  # noqa: E402

HIDDEN = [32, 16, 8]

# name -> dict(kind, network, kwargs for the constructor, kwargs for fit, accepted inputs)
# pbnn_*bayesK: the last K layers, counting the output layer, are Bayesian.
CONFIGS = {
    "bnn": dict(kind="bnn", hidden=[16, 8], fit=dict(num_warmup=300, num_samples=300)),
    "pbnn_bayes2": dict(kind="pbnn", hidden=HIDDEN, init=dict(num_bayesian_layers=2),
                        fit=dict(num_warmup=300, num_samples=300, sgd_epochs=1000)),
    "pbnn_bayes3": dict(kind="pbnn", hidden=HIDDEN, init=dict(num_bayesian_layers=3),
                        fit=dict(num_warmup=300, num_samples=300, sgd_epochs=1000)),
    "pbnn_conv_bayes2": dict(kind="pbnn", net="conv2d", init=dict(num_bayesian_layers=2),
                             fit=dict(num_warmup=300, num_samples=300, sgd_epochs=500),
                             inputs=("image2d",)),
}


def make_net(nb, cfg):
    if cfg.get("net") == "conv2d":
        return nb.FlaxConvNet(input_dim=2, conv_layers=[8, 16], fc_layers=[32, 8], target_dim=1)
    return nb.FlaxMLP(cfg["hidden"], 1)


def compatible(task, config):
    return TASK_INPUTS[task] in CONFIGS[config].get("inputs", ("vector",))


def git_sha(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def git_dirty(path):
    """True if tracked files differ from HEAD (e.g. `ab.py --b .` with uncommitted changes)."""
    try:
        return bool(subprocess.check_output(
            ["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    except Exception:
        return None


def metrics(mean, var, y_true, y_noisy, mask=None):
    mean, var = np.asarray(mean, float).ravel(), np.asarray(var, float).ravel()
    if mask is not None:
        mean, var, y_true, y_noisy = mean[mask], var[mask], y_true[mask], y_noisy[mask]
    sd = np.sqrt(var)
    coverage = float(np.mean(np.abs(y_noisy - mean) <= 1.96 * sd))
    return dict(
        rmse=float(np.sqrt(np.mean((mean - y_true) ** 2))),
        nll=float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (y_noisy - mean) ** 2 / var)),
        coverage95=coverage,
        coverage_error=abs(coverage - 0.95),
    )


def init_kwargs(nb, cfg):
    """Constructor kwargs. Refs from before num_bayesian_layers get the equivalent
    num_probabilistic_layers: N = K - 1 for the MLPs and ConvNets used here."""
    kw = dict(cfg.get("init", {}))
    if "num_bayesian_layers" in kw and \
            "num_bayesian_layers" not in inspect.signature(nb.PartialBNN.__init__).parameters:
        kw["num_probabilistic_layers"] = kw.pop("num_bayesian_layers") - 1
    return kw


def run_one(nb, jax, task_name, config_name, seed):
    data = TASKS[task_name](seed)
    cfg = CONFIGS[config_name]
    net = make_net(nb, cfg)
    model = nb.BNN(net) if cfg["kind"] == "bnn" else nb.PartialBNN(net, **init_kwargs(nb, cfg))
    t = time.time()
    model.fit(data["X_train"], data["y_train"], progress_bar=False,
              rng_key=jax.random.PRNGKey(seed), **cfg["fit"])
    fit_seconds = time.time() - t
    mean, var = model.predict(data["X_test"])
    extra = model.mcmc.get_extra_fields()
    rec = dict(fit_seconds=fit_seconds,
               divergences=int(np.sum(extra["diverging"])) if "diverging" in extra else None,
               **metrics(mean, var, data["y_test_true"], data["y_test_noisy"]))
    rec.update({f"gap_{k}": v for k, v in
                metrics(mean, var, data["y_test_true"], data["y_test_noisy"], data["gap"]).items()})
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--label", default=None, help="stored with every record (e.g. 'A' or 'B')")
    args = p.parse_args()

    import jax
    import neurobayes as nb
    nb_path = os.path.dirname(os.path.dirname(os.path.abspath(nb.__file__)))
    meta = dict(label=args.label, neurobayes_path=nb_path, git_sha=git_sha(nb_path),
                git_dirty=git_dirty(nb_path), jax=jax.__version__, python=platform.python_version())
    print(f"neurobayes from {nb_path} ({meta['git_sha']}), jax {jax.__version__}", flush=True)

    with open(args.out, "a") as fh:
        for task in args.tasks:
            for config in args.configs:
                if not compatible(task, config):
                    continue
                for seed in args.seeds:
                    rec = dict(task=task, config=config, seed=seed, **meta)
                    try:
                        rec.update(status="ok", **run_one(nb, jax, task, config, seed))
                    except Exception as e:  # record failures instead of aborting the run
                        rec.update(status="error", error=f"{type(e).__name__}: {e}",
                                   traceback=traceback.format_exc(limit=3))
                    print(json.dumps(rec), file=fh, flush=True)
                    summary = (f"nll={rec['nll']:.3f} rmse={rec['rmse']:.3f} cov={rec['coverage95']:.2f}"
                               if rec["status"] == "ok" else rec["error"])
                    print(f"{task:15s} {config:11s} seed={seed} {summary}", flush=True)


if __name__ == "__main__":
    main()
