"""
Shared pytest configuration.

Reference ("golden") outputs live in tests/golden/<module>.npz. Tests compare
against them with the `golden` fixture; after an intentional change in numerical
behaviour, regenerate them with

    pytest tests/test_golden.py --update-golden

and commit the updated .npz files together with the change, so the PR shows it.
"""
import re
from pathlib import Path

import numpy as np
import pytest

GOLDEN_DIR = Path(__file__).parent / "golden"


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", default=False,
                     help="Regenerate reference outputs in tests/golden/ instead of comparing")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "acceptance: end-to-end fits checked against accuracy and uncertainty ranges "
                   "(slow; deselect with -m 'not acceptance')")


class GoldenStore:
    """Reference arrays for one test module, keyed '<test name>/<key>'."""

    def __init__(self, module_name: str, update: bool):
        self.path = GOLDEN_DIR / f"{module_name}.npz"
        self.update = update
        self.reference = dict(np.load(self.path)) if self.path.exists() else {}
        self.new = {}

    def check(self, test_name: str, key: str, value, rtol: float = 1e-5, atol: float = 1e-6):
        name = f"{test_name}/{key}"
        value = np.asarray(value)
        if self.update:
            self.new[name] = value
            return
        if name not in self.reference:
            pytest.fail(f"No reference value '{name}' in {self.path.name}. "
                        "Run `pytest --update-golden` to create it.")
        ref = self.reference[name]
        assert value.shape == ref.shape, f"{name}: shape {value.shape} != reference {ref.shape}"
        np.testing.assert_allclose(
            value, ref, rtol=rtol, atol=atol,
            err_msg=f"{name} differs from its reference. If the change is intentional, "
                    "run `pytest --update-golden` and commit tests/golden/.")

    def save(self):
        if self.update and self.new:
            GOLDEN_DIR.mkdir(exist_ok=True)
            # keep references of tests that were not run (e.g. deselected with -k)
            merged = {**self.reference, **self.new}
            np.savez_compressed(self.path, **merged)


@pytest.fixture(scope="module")
def _golden_store(request):
    store = GoldenStore(request.module.__name__.split(".")[-1],
                        request.config.getoption("--update-golden"))
    yield store
    store.save()


@pytest.fixture
def golden(_golden_store, request):
    """golden(key, value, rtol=..., atol=...) compares value with the stored reference."""
    test_name = re.sub(r"[^\w\-\[\]]", "_", request.node.name)
    return lambda key, value, **tol: _golden_store.check(test_name, key, value, **tol)
