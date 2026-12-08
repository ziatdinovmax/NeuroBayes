"""
A/B comparison of two versions of NeuroBayes on the benchmark tasks.

Each side ("arm") is a git ref, checked out into a temporary git worktree, or a
directory containing a neurobayes source tree (e.g. `.` for the current working
tree with uncommitted changes). benchmarks/runner.py from *this* checkout is run
against it, so
both arms use identical tasks, configs and seeds in the same Python
environment. Results are paired by (task, config, seed) and compared with a
paired bootstrap; a metric counts as a regression only if it is worse by more
than its threshold AND the 95% confidence interval excludes zero.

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


def _is_source_tree(path):
    return os.path.isdir(os.path.join(path, "neurobayes"))


def run_arm(ref, label, out, seeds, tasks, configs):
    """Run the benchmark against a git ref (temporary worktree) or a source directory."""
    with tempfile.TemporaryDirectory(prefix=f"nb-ab-{label}-") as tmp:
        use_dir = _is_source_tree(ref)
        wt = os.path.abspath(ref) if use_dir else os.path.join(tmp, "src")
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
        finally:
            if not use_dir:
                subprocess.run(["git", "-C", REPO, "worktree", "remove", "--force", wt], check=False)


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def paired_bootstrap(diffs, n_boot=5000, seed=0):
    diffs = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(n_boot, len(diffs)))].mean(1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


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

    groups = defaultdict(list)
    for k in set(a) & set(b):
        if a[k]["status"] == "ok" and b[k]["status"] == "ok":
            groups[k[1]].append((a[k], b[k]))

    rows = []
    for config, pairs in sorted(groups.items()):
        for metric, (lower_better, thr, thr_type, gated) in METRICS.items():
            vals = [(ra.get(metric), rb.get(metric)) for ra, rb in pairs]
            vals = [(x, y) for x, y in vals if x is not None and y is not None]
            if not vals:
                continue
            xa, xb = np.array(vals, float).T
            mean_d, lo, hi = paired_bootstrap(xb - xa)
            scale = np.mean(np.abs(xa)) if thr_type == "rel" else 1.0
            threshold = thr * scale
            worse_sign = 1 if lower_better else -1
            if worse_sign * lo > 0 and worse_sign * mean_d > threshold:
                verdict = "worse"
            elif worse_sign * hi < 0 and -worse_sign * mean_d > threshold:
                verdict = "better"
            else:
                verdict = "no clear difference"
            rows.append(dict(config=config, metric=metric, n=len(xa), a=float(xa.mean()),
                             b=float(xb.mean()), diff=mean_d, ci=(lo, hi), threshold=threshold,
                             verdict=verdict, gated=gated))
    return rows, problems


def report(rows, problems, label_a, label_b):
    lines = [f"## A/B: A = `{label_a}`, B = `{label_b}`", "",
             "Paired over (task, seed); diff = B − A with a 95% bootstrap CI. A metric is "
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

    if args.compare:
        path_a, path_b = args.compare
        label_a, label_b = path_a, path_b
    else:
        if not (args.a and args.b):
            p.error("--a and --b are required unless --compare is used")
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
        label_a = args.a + (f" ({args.a_config})" if args.a_config else "")
        label_b = args.b + (f" ({args.b_config})" if args.b_config else "")

    rows, problems = compare(load(path_a), load(path_b),
                             pair_on_config=not (args.a_config or args.b_config))
    text, regressions = report(rows, problems, label_a, label_b)
    with open(os.path.join(args.workdir, args.report), "w") as fh:
        fh.write(text + "\n")
    print(text)
    sys.exit(1 if regressions or problems else 0)


if __name__ == "__main__":
    main()
