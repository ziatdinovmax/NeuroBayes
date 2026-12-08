"""
Acceptance tests: small end-to-end fits (pre-training, selection, NUTS, predict)
on easy problems where a working model has a predictable answer. Each model
must be accurate, estimate the noise, give calibrated 95% intervals, and be more
uncertain where it has no data. Ranges hold for the median over three seeds.

These complement the other tests: test_model_consistency checks the wiring,
test_exact_posterior checks the sampler against closed-form posteriors, and
benchmarks/ab.py measures differences between versions on harder problems.

They take a few minutes, so pytest.ini deselects them by default. Run them with
    pytest -m acceptance
"""
import numpy as np
import jax
import numpyro
import numpyro.distributions as dist
import pytest

import neurobayes as nb
from neurobayes.flax_nets import deterministic_nn

pytestmark = pytest.mark.acceptance

SEEDS = (0, 1, 2)
NOISE = 0.1
NUTS = dict(num_warmup=300, num_samples=300, progress_bar=False)


# ---------------------------------------------------------------- tasks
def _split(x_train, y_train, x_test, f_test, noise_test, gap, gen):
    return dict(X_train=np.asarray(x_train, np.float32), y_train=np.asarray(y_train, np.float32),
                X_test=np.asarray(x_test, np.float32), f_test=f_test,
                y_test=f_test + noise_test * gen.normal(size=f_test.shape),
                noise_test=np.broadcast_to(noise_test, f_test.shape), gap=gap)


def smooth1d(seed):
    """sin curve, constant noise, no training data in (0.0, 0.6)."""
    gen = np.random.default_rng(seed)
    f = lambda x: np.sin(3 * x) + 0.5 * x       # noqa: E731
    x = gen.uniform(-1, 1, 400)
    x = x[(x < 0.0) | (x > 0.6)][:60]
    xt = np.linspace(-1, 1, 300)
    gap = (xt > 0.05) & (xt < 0.55)
    return _split(x[:, None], f(x) + NOISE * gen.normal(size=len(x)), xt[:, None], f(xt), NOISE, gap, gen)


def hetero1d(seed):
    """Noise sd rises from 0.05 to 0.35 across the input range."""
    gen = np.random.default_rng(seed)
    f = lambda x: np.sin(3 * x)                 # noqa: E731
    sd = lambda x: 0.05 + 0.15 * (x + 1)        # noqa: E731
    x = gen.uniform(-1, 1, 200)
    xt = np.linspace(-1, 1, 300)
    return _split(x[:, None], f(x) + sd(x) * gen.normal(size=len(x)), xt[:, None], f(xt), sd(xt),
                  np.zeros(len(xt), bool), gen)


def peaks1d(seed):
    """Spectra with one Gaussian peak; target is the peak position. Positions
    in (13, 16) are held out."""
    gen = np.random.default_rng(seed)
    grid = np.arange(24)

    def spectra(pos):
        s = np.exp(-0.5 * ((grid[None] - pos[:, None]) / 1.5) ** 2)
        return (s + 0.03 * gen.normal(size=s.shape))[..., None]

    pos = gen.uniform(3, 21, 400)
    pos = pos[(pos < 13) | (pos > 16)][:100]
    post = np.linspace(3, 21, 300)
    gap = (post > 13.5) & (post < 15.5)
    target = lambda p: (p - 12) / 6             # noqa: E731
    return _split(spectra(pos), target(pos) + NOISE * gen.normal(size=len(pos)),
                  spectra(post), target(post), NOISE, gap, gen)


def tokens(seed):
    """Sequences of 6 tokens; target counts token 1 minus token 2."""
    gen = np.random.default_rng(seed)
    f = lambda s: ((s == 1).sum(1) - (s == 2).sum(1)) / 3.0     # noqa: E731
    s, st = gen.integers(0, 4, (200, 6)), gen.integers(0, 4, (300, 6))
    d = _split(s, f(s) + NOISE * gen.normal(size=len(s)), st, f(st), NOISE, np.zeros(len(st), bool), gen)
    d["X_train"], d["X_test"] = s.astype(np.int32), st.astype(np.int32)
    return d


def blobs(seed):
    """Three Gaussian classes in 2D, well separated (Bayes accuracy ~0.97)."""
    gen = np.random.default_rng(seed)
    centres = 2.0 * np.array([[np.cos(a), np.sin(a)] for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)])

    def draw(n):
        c = gen.integers(0, 3, n)
        return (centres[c] + 0.7 * gen.normal(size=(n, 2))).astype(np.float32), c
    X, c = draw(150)
    Xt, ct = draw(600)
    return dict(X_train=X, y_train=c, X_test=Xt, y_test=ct)


# ---------------------------------------------------------------- models
def _variance_model(X, p):
    return (p["a"] + p["b"] * (X[:, :1] + 1)) ** 2


def _variance_prior():
    return {"a": numpyro.sample("a", dist.HalfNormal(0.5)), "b": numpyro.sample("b", dist.HalfNormal(0.5))}


SGD = dict(sgd_epochs=1000)
MODELS = {
    # name: (task, constructor, extra fit kwargs)
    "bnn": ("smooth1d", lambda: nb.BNN(nb.FlaxMLP([16], 1)), {}),
    "pbnn": ("smooth1d", lambda: nb.PartialBNN(nb.FlaxMLP([32, 16], 1), num_probabilistic_layers=1), SGD),
    "pbnn_neurons": ("smooth1d", lambda: nb.PartialBNN(nb.FlaxMLP([32, 16], 1), num_probabilistic_layers=0),
                     dict(SGD, select_neurons_config=dict(method="magnitude", layer_names=["Dense1"],
                                                          num_pairs_per_layer=64))),
    "pbnn_conv": ("peaks1d", lambda: nb.PartialBNN(nb.FlaxConvNet(1, [4, 8], [16], 1),
                                                   num_probabilistic_layers=1), SGD),
    "pbnn_transformer": ("tokens", lambda: nb.PartialBNN(nb.FlaxTransformer(
        vocab_size=4, d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout_rate=0.0,
        max_seq_length=6), num_probabilistic_layers=1), SGD),
    "het_bnn": ("hetero1d", lambda: nb.HeteroskedasticBNN(nb.FlaxMLP2Head([16], 1)), {}),
    "het_pbnn": ("hetero1d", lambda: nb.HeteroskedasticPartialBNN(nb.FlaxMLP2Head([32, 16], 1),
                                                                  num_probabilistic_layers=1), SGD),
    "het_variance_model": ("hetero1d", lambda: nb.VarianceModelHeteroskedasticBNN(
        nb.FlaxMLP([16], 1), _variance_model, _variance_prior), {}),
    "cls_bnn": ("blobs", lambda: nb.BNN(nb.FlaxMLP([16], 3), num_classes=3), {}),
    "cls_bnn_probs": ("blobs", lambda: nb.BNN(nb.FlaxMLP([16], 3, classification=True), num_classes=3), {}),
    "cls_pbnn": ("blobs", lambda: nb.PartialBNN(nb.FlaxMLP([32, 16], 3), num_probabilistic_layers=1,
                                                num_classes=3), SGD),
}
TASKS = dict(smooth1d=smooth1d, hetero1d=hetero1d, peaks1d=peaks1d, tokens=tokens, blobs=blobs)


def evaluate(name, seed):
    task, make, fit_kw = MODELS[name]
    d = TASKS[task](seed)
    model = make()
    model.fit(d["X_train"], d["y_train"], rng_key=jax.random.PRNGKey(seed), **NUTS, **fit_kw)
    mean, var = (np.asarray(a) for a in model.predict(d["X_test"]))
    if task == "blobs":
        p = mean                                                    # (n, 3) mean probabilities
        conf, pred = p.max(1), p.argmax(1)
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = sum(abs((pred[bins == b] == d["y_test"][bins == b]).mean() - conf[bins == b].mean())
                  * (bins == b).mean() for b in np.unique(bins))
        return dict(accuracy=(pred == d["y_test"]).mean(), ece=ece,
                    nll=-np.log(p[np.arange(len(p)), d["y_test"]] + 1e-12).mean())

    mean, sd = mean[:, 0], np.sqrt(var[:, 0])
    ins = ~d["gap"]
    z = (d["y_test"] - mean) / sd
    out = dict(rmse=np.sqrt(np.mean((mean - d["f_test"])[ins] ** 2)) / NOISE,     # in units of noise sd
               coverage=np.mean(np.abs(z[ins]) < 1.96))
    if d["gap"].any():
        # model uncertainty about the mean (no observation noise), gap vs near data
        mu = model.sample_from_posterior(jax.random.PRNGKey(0), model.set_data(d["X_test"]),
                                         model.get_samples(), return_sites=["mu"])["mu"]
        epi = np.asarray(mu)[..., 0].std(0)
        out["gap_sd_ratio"] = epi[d["gap"]].mean() / epi[ins].mean()
    if hasattr(model, "predict_noise"):
        noise = np.asarray(model.predict_noise(d["X_test"])[0])[:, 0]
        true = d["noise_test"]
        out["noise_ratio"] = np.median(noise / true)
        out["noise_corr"] = np.corrcoef(noise, true)[0, 1]
    else:
        out["noise_ratio"] = float(np.asarray(model.get_samples()["sig"]).mean()) / NOISE
    return out


# ---------------------------------------------------------------- acceptance ranges
# Set from the median over SEEDS of the current models, with a margin.
# rmse: error of the predictive mean against the true function, in units of the
#   noise sd (a model that only predicts the average scores ~7 on smooth1d).
# coverage: fraction of noisy test targets inside the 95% predictive interval.
# noise_ratio: estimated / true noise sd. noise_corr: estimated vs true noise profile.
# gap_sd_ratio: model uncertainty about the mean where there is no training data,
#   relative to where there is.
REGRESSION = dict(rmse=(None, 0.75), coverage=(0.88, 0.99), noise_ratio=(0.75, 1.33),
                  noise_corr=(0.9, None), gap_sd_ratio=(1.5, None))
CLASSIFICATION = dict(accuracy=(0.93, None), ece=(None, 0.06), nll=(None, 0.15))

# name: (bug present?, reason). Present bugs are strict xfails: once fixed, the test
# must pass. The softmax fix (#59) adds deterministic_nn.log_class_probs; checking for
# it lets this file and #59 merge in either order. Remove the entry once both are in.
KNOWN_BUGS = {
    "cls_bnn_probs": (not hasattr(deterministic_nn, "log_class_probs"),
                      "Known bug: FlaxMLP(classification=True) outputs probabilities and BNN "
                      "applies softmax again, so predictions are badly underconfident "
                      "(ECE ~0.42). Fixed by #59."),
}


def _cases():
    for name in MODELS:
        marks = []
        if name in KNOWN_BUGS:
            present, reason = KNOWN_BUGS[name]
            marks = [pytest.mark.xfail(present, strict=True, raises=AssertionError, reason=reason)]
        yield pytest.param(name, marks=marks, id=name)


@pytest.mark.parametrize("name", list(_cases()))
def test_model_is_accurate_and_calibrated(name):
    runs = [evaluate(name, seed) for seed in SEEDS]
    ranges = CLASSIFICATION if MODELS[name][0] == "blobs" else REGRESSION
    failures = []
    for metric, (lo, hi) in ranges.items():
        if metric not in runs[0]:
            continue
        value = float(np.median([r[metric] for r in runs]))
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            failures.append(f"{metric} = {value:.3f}, expected in [{lo}, {hi}] "
                            f"(per seed: {[round(float(r[metric]), 3) for r in runs]})")
    assert not failures, f"{name}:\n  " + "\n  ".join(failures)
