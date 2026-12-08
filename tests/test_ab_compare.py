"""Tests for the paired comparison in benchmarks/ab.py, using synthetic results."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
import ab  # noqa: E402


def records(nll, rmse, cov_err, config="pbnn", status="ok"):
    out = []
    for i, (n, r, c) in enumerate(zip(nll, rmse, cov_err)):
        out.append(dict(task=f"t{i % 3}", config=config, seed=i // 3, status=status,
                        nll=n, rmse=r, coverage_error=c, gap_nll=n, gap_rmse=r,
                        gap_coverage_error=c, fit_seconds=5.0, divergences=0))
    return out


def verdicts(rows):
    return {r["metric"]: r["verdict"] for r in rows}


def test_identical_results_show_no_difference():
    gen = np.random.default_rng(0)
    a = records(gen.normal(0.5, 0.2, 12), gen.uniform(0.2, 0.4, 12), gen.uniform(0, 0.05, 12))
    rows, problems = ab.compare(a, [dict(r) for r in a])
    assert not problems
    assert set(verdicts(rows).values()) == {"no clear difference"}
    _, regressions = ab.report(rows, problems, "A", "B")
    assert regressions == []


def test_consistent_large_regression_is_flagged():
    gen = np.random.default_rng(1)
    nll = gen.normal(0.5, 0.2, 12)
    a = records(nll, np.full(12, 0.3), np.full(12, 0.01))
    b = records(nll + 0.4 + gen.normal(0, 0.05, 12), np.full(12, 0.3), np.full(12, 0.01))
    rows, _ = ab.compare(a, b)
    v = verdicts(rows)
    assert v["nll"] == "worse" and v["gap_nll"] == "worse"
    assert v["rmse"] == "no clear difference"
    _, regressions = ab.report(rows, [], "A", "B")
    assert {r["metric"] for r in regressions} == {"nll", "gap_nll"}


def test_improvement_is_not_a_regression():
    gen = np.random.default_rng(2)
    rmse = gen.uniform(0.3, 0.5, 12)
    rows, _ = ab.compare(records(np.zeros(12), rmse, np.zeros(12)),
                         records(np.zeros(12), rmse * 0.7, np.zeros(12)))
    assert verdicts(rows)["rmse"] == "better"


def test_small_or_noisy_changes_are_not_flagged():
    gen = np.random.default_rng(3)
    nll = gen.normal(0.5, 0.2, 12)
    # mean shift (+0.02) below the 0.05 threshold
    rows, _ = ab.compare(records(nll, np.full(12, .3), np.zeros(12)),
                         records(nll + 0.02, np.full(12, .3), np.zeros(12)))
    assert verdicts(rows)["nll"] == "no clear difference"
    # large but inconsistent changes: CI includes zero
    rows, _ = ab.compare(records(nll, np.full(12, .3), np.zeros(12)),
                         records(nll + gen.normal(0, 1.0, 12), np.full(12, .3), np.zeros(12)))
    assert verdicts(rows)["nll"] == "no clear difference"


def test_failed_and_unpaired_runs_are_reported():
    a = records([0.5] * 6, [0.3] * 6, [0.0] * 6)
    b = records([0.5] * 6, [0.3] * 6, [0.0] * 6)
    b[0]["status"], b[0]["error"] = "error", "KeyError: 'x'"
    rows, problems = ab.compare(a, b[:-1])
    assert len(problems) == 2
    assert any("KeyError" in p for p in problems)
    assert all(r["n"] == 4 for r in rows)


def test_config_comparison_pairs_by_task_and_seed():
    a = records([0.5] * 6, [0.3] * 6, [0.0] * 6, config="pbnn_bayes2")
    b = records([0.9] * 6, [0.3] * 6, [0.0] * 6, config="pbnn_bayes3")
    rows, problems = ab.compare(a, b, pair_on_config=False)
    assert not problems
    assert verdicts(rows)["nll"] == "worse"


def test_regression_on_a_single_task_is_flagged():
    # four tasks x three seeds; only task t3 gets consistently worse. Resampling all
    # pairs together would mistake the between-task spread for noise.
    gen = np.random.default_rng(4)
    nll = np.repeat([0.2, 0.8, 1.5, 3.0], 3) + gen.normal(0, 0.02, 12)
    a = records(nll, np.full(12, .3), np.zeros(12))
    for i, r in enumerate(a):
        r["task"], r["seed"] = f"t{i // 3}", i % 3
    b = [dict(r) for r in a]
    for r in b[9:]:
        r["nll"] = r["gap_nll"] = r["nll"] + 0.5 + gen.normal(0, 0.05)
    rows, _ = ab.compare(a, b)
    assert verdicts(rows)["nll"] == "worse"


def test_higher_is_better_metric(monkeypatch):
    monkeypatch.setattr(ab, "METRICS", {"coverage95": (False, 0.02, "abs", True)})
    gen = np.random.default_rng(5)
    cov = gen.uniform(0.85, 0.95, 12)

    def recs(values):
        return [dict(r, coverage95=v) for r, v in zip(records(cov, cov, cov), values)]

    def verdict(shift, noise):
        rows, _ = ab.compare(recs(cov), recs(cov + shift + gen.normal(0, noise, 12)))
        return verdicts(rows)["coverage95"]

    assert verdict(-0.1, 0.01) == "worse"
    assert verdict(+0.1, 0.01) == "better"
    # a gain whose CI includes zero is neither
    assert verdict(+0.05, 0.3) == "no clear difference"
    assert verdict(-0.05, 0.3) == "no clear difference"


def test_non_finite_metrics_are_problems():
    a = records([0.5] * 6, [0.3] * 6, [0.0] * 6)
    b = records([0.5] * 6, [0.3] * 6, [0.0] * 6)
    b[2]["nll"] = float("nan")
    b[3]["rmse"] = float("inf")
    rows, problems = ab.compare(a, b)
    assert len(problems) == 2 and all("non-finite" in p for p in problems)
    _, regressions = ab.report(rows, problems, "A", "B")
    assert regressions == []    # reported as problems, which make ab.py exit 1


def test_paired_bootstrap_falls_back_without_repeated_seeds():
    diffs = np.array([0.1, 0.3, -0.2, 0.4])
    # one pair per task: stratified resampling would give a zero-width CI
    _, lo, hi = ab.paired_bootstrap(diffs, strata=["a", "b", "c", "d"])
    assert lo < hi
