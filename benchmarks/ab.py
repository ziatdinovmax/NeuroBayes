"""
A/B comparison of two versions of NeuroBayes on the benchmark tasks.

Each side ("arm") is a git ref, checked out into a temporary git worktree, or a
directory containing a neurobayes source tree (e.g. `.` for the current working
tree with uncommitted changes). benchmarks/runner.py from *this* checkout is run
against it, so
both arms use identical tasks, configs and seeds in the same Python
environment. Results are paired by (task, config, seed) and compared with a
paired bootstrap that resamples seeds within each task; a metric counts as a
regression only if it is worse by more than its threshold AND the 95% confidence
interval excludes zero. Failed runs and non-finite metrics are reported as
problems.

    python benchmarks/ab.py --a main --b HEAD                      # refs
    python benchmarks/ab.py --a main --b .                         # uncommitted changes
    python benchmarks/ab.py --a main --b main --a-config pbnn_bayes2 --b-config pbnn_bayes3   # configs
    python benchmarks/ab.py --compare a.jsonl b.jsonl               # existing results

Exit code 1 if any gated metric regressed (usable as a CI gate), else 0.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# metric: (lower_is_better, threshold, threshold_type, gated)
# relative thresholds are fractions of the mean |A| value; absolute are in metric units.
METRICS = {
    "rmse":               (True, 0.05, "rel", True),
    "nll":                (True, 0.05, "abs", True),
    "coverage_error":     (True, 0.02, "abs", True),
    "gap_rmse":           (True, 0.05, "rel", True),
    "gap_nll":            (True, 0.10, "abs", True),
    "gap_coverage_error": (True, 0.05, "abs", True),
    "divergences":        (True, 1.0, "abs", False),
    "fit_seconds":        (True, 0.25, "rel", False),   # wall time is noisy: report only
}


def _source_dir(ref):
    """The neurobayes source tree a directory argument refers to, or None for a git ref.

    A directory inside a git working tree stands for that whole working tree, so
    `--b .` works from any subdirectory of the checkout.
    """
    if not os.path.isdir(ref):
        return None
    top = subprocess.run(["git", "-C", ref, "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    path = top.stdout.strip() if top.returncode == 0 else os.path.abspath(ref)
    return path if os.path.isdir(os.path.join(path, "neurobayes")) else None


def run_arm(ref, label, out, seeds, tasks, configs):
    """Run the benchmark against a git ref (temporary worktree) or a source directory."""
    with tempfile.TemporaryDirectory(prefix=f"nb-ab-{label}-") as tmp:
        src = _source_dir(ref)
        use_dir = src is not None
        wt = src if use_dir else os.path.join(tmp, "src")
        if not use_dir:
            subprocess.run(["git", "-C", REPO, "worktree", "add", "--detach", "-q", wt, ref], check=True)
        try:
            env = {**os.environ, "PYTHONPATH": wt + os.pathsep + os.environ.get("PYTHONPATH", "")}
            cmd = [sys.executable, os.path.join(HERE, "runner.py"), "--out", out, "--label", label,
                   "--seeds", *map(str, seeds)]
            if tasks:
                cmd += ["--tasks", *tasks]
            if configs:
                cmd += ["--configs", *configs]
            # run from outside the repo so `import neurobayes` resolves to the worktree
            subprocess.run(cmd, check=True, env=env, cwd=tmp)
            # make sure the runs really used this arm's code (not e.g. an installed copy)
            used = {os.path.realpath(r["neurobayes_path"]) for r in load(out)}
            if used - {os.path.realpath(wt)}:
                raise RuntimeError(f"arm {label} should import neurobayes from {wt}, "
                                   f"but the runs imported it from {sorted(used)}")
        finally:
            if not use_dir:
                subprocess.run(["git", "-C", REPO, "worktree", "remove", "--force", wt], check=False)


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def paired_bootstrap(diffs, strata=None, n_boot=5000, seed=0):
    """Mean of the paired differences and its 95% bootstrap CI.

    With `strata` (the task of each pair), pairs are resampled within each task, so
    the CI reflects seed-to-seed variation only: differences between tasks are not
    treated as noise, and a consistent change on a single task is not drowned out.
    That needs at least two pairs per task; otherwise all pairs are resampled together.
    """
    diffs = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    groups = [diffs]
    if strata is not None:
        strata = np.asarray(strata)
        by_task = [diffs[strata == s] for s in np.unique(strata)]
        if min(len(g) for g in by_task) >= 2:
            groups = by_task
    sums = sum(g[rng.integers(0, len(g), size=(n_boot, len(g)))].sum(1) for g in groups)
    means = sums / len(diffs)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _finite(x):
    return x is None or np.isfinite(x)


def compare(recs_a, recs_b, pair_on_config=True):
    """Return per-(config, metric) verdict rows and a list of unpaired/failed runs."""
    def key(r):
        return (r["task"], r["config"] if pair_on_config else "*", r["seed"])

    a = {key(r): r for r in recs_a}
    b = {key(r): r for r in recs_b}
    problems = []
    for k in sorted(set(a) | set(b)):
        ra, rb = a.get(k), b.get(k)
        if ra is None or rb is None:
            problems.append(f"{k}: only in {'A' if rb is None else 'B'}")
        elif ra["status"] != "ok" or rb["status"] != "ok":
            problems.append(f"{k}: A={ra['status']} B={rb['status']} "
                            f"{ra.get('error', '') or rb.get('error', '')}")
        else:
            bad = [f"{metric} {arm}={r[metric]}" for metric in METRICS
                   for arm, r in (("A", ra), ("B", rb)) if not _finite(r.get(metric))]
            if bad:
                problems.append(f"{k}: non-finite " + ", ".join(bad))

    groups = defaultdict(list)
    for k in set(a) & set(b):
        if a[k]["status"] == "ok" and b[k]["status"] == "ok":
            groups[k[1]].append((k[0], a[k], b[k]))

    rows = []
    for config, pairs in sorted(groups.items()):
        for metric, (lower_better, thr, thr_type, gated) in METRICS.items():
            vals = [(task, ra.get(metric), rb.get(metric)) for task, ra, rb in pairs]
            # non-finite values are listed as problems above
            vals = [(t, x, y) for t, x, y in vals
                    if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
            if not vals:
                continue
            tasks = [t for t, _, _ in vals]
            xa, xb = np.array([(x, y) for _, x, y in vals], float).T
            mean_d, lo, hi = paired_bootstrap(xb - xa, strata=tasks)
            scale = np.mean(np.abs(xa)) if thr_type == "rel" else 1.0
            threshold = thr * scale
            # in "worse" units (positive = worse) the CI is (lo, hi) or (-hi, -lo)
            worse_sign = 1 if lower_better else -1
            worse_lo, worse_hi = sorted((worse_sign * lo, worse_sign * hi))
            if worse_lo > 0 and worse_sign * mean_d > threshold:
                verdict = "worse"
            elif worse_hi < 0 and -worse_sign * mean_d > threshold:
                verdict = "better"
            else:
                verdict = "no clear difference"
            rows.append(dict(config=config, metric=metric, n=len(xa), a=float(xa.mean()),
                             b=float(xb.mean()), diff=mean_d, ci=(lo, hi), threshold=threshold,
                             verdict=verdict, gated=gated))
    return rows, problems


def report(rows, problems, label_a, label_b):
    lines = [f"## A/B: A = `{label_a}`, B = `{label_b}`", "",
             "Paired over (task, seed); diff = B − A with a 95% bootstrap CI (seeds resampled "
             "within each task). A metric is "
             "*worse*/*better* only if the CI excludes 0 and the change exceeds the threshold.", "",
             "| config | metric | n | A | B | B − A [95% CI] | threshold | verdict |",
             "|---|---|---|---|---|---|---|---|"]
    icon = {"worse": "❌ worse", "better": "✅ better", "no clear difference": "·"}
    for r in rows:
        v = icon[r["verdict"]] + ("" if r["gated"] or r["verdict"] == "no clear difference" else " (not gated)")
        lines.append(f"| {r['config']} | {r['metric']} | {r['n']} | {r['a']:.4g} | {r['b']:.4g} | "
                     f"{r['diff']:+.4g} [{r['ci'][0]:+.3g}, {r['ci'][1]:+.3g}] | {r['threshold']:.3g} | {v} |")
    regressions = [r for r in rows if r["gated"] and r["verdict"] == "worse"]
    lines += ["", f"**Gated regressions: {len(regressions)}**"
              + ("" if not regressions else " — " + ", ".join(f"{r['config']}/{r['metric']}" for r in regressions))]
    if problems:
        lines += ["", "**Runs that failed or could not be paired:**", *[f"- {p}" for p in problems]]
    return "\n".join(lines), regressions


def describe(ref, results_path):
    """Label for an arm: the ref, its commit, and whether it had uncommitted changes."""
    recs = load(results_path)
    sha = recs[0].get("git_sha") if recs else None
    if not sha:
        return ref
    dirty = " + uncommitted changes" if recs[0].get("git_dirty") else ""
    return f"{ref} @ {sha[:10]}{dirty}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", help="git ref for arm A (baseline)")
    p.add_argument("--b", help="git ref for arm B (candidate)")
    p.add_argument("--a-config", help="compare this config on A ...")
    p.add_argument("--b-config", help="... with this config on B (pairs by task and seed)")
    p.add_argument("--compare", nargs=2, metavar=("A_JSONL", "B_JSONL"), help="compare existing results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--configs", nargs="+")
    p.add_argument("--workdir", default=".", help="where result files and the report are written")
    p.add_argument("--report", default="ab_report.md")
    args = p.parse_args()
    # runner.py runs in a temporary directory, so result paths must not be relative
    args.workdir = os.path.abspath(args.workdir)

    if args.compare:
        path_a, path_b = args.compare
        label_a, label_b = path_a, path_b
    else:
        if not (args.a and args.b):
            p.error("--a and --b are required unless --compare is used")
        if bool(args.a_config) != bool(args.b_config):
            p.error("--a-config and --b-config must be given together")
        os.makedirs(args.workdir, exist_ok=True)
        path_a = os.path.join(args.workdir, "ab_A.jsonl")
        path_b = os.path.join(args.workdir, "ab_B.jsonl")
        for path in (path_a, path_b):
            if os.path.exists(path):
                os.remove(path)
        cfg_a = [args.a_config] if args.a_config else args.configs
        cfg_b = [args.b_config] if args.b_config else args.configs
        run_arm(args.a, "A", path_a, args.seeds, args.tasks, cfg_a)
        run_arm(args.b, "B", path_b, args.seeds, args.tasks, cfg_b)
        label_a = describe(args.a, path_a) + (f" ({args.a_config})" if args.a_config else "")
        label_b = describe(args.b, path_b) + (f" ({args.b_config})" if args.b_config else "")

    rows, problems = compare(load(path_a), load(path_b),
                             pair_on_config=not (args.a_config or args.b_config))
    text, regressions = report(rows, problems, label_a, label_b)
    with open(os.path.join(args.workdir, args.report), "w") as fh:
        fh.write(text + "\n")
    print(text)
    sys.exit(1 if regressions or problems else 0)


if __name__ == "__main__":
    main()
