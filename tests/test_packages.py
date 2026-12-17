"""Un cas de test par paquet : la phase 0 prouve que la structure importe."""

import importlib

import pytest

PACKAGES = [
    "training_diag",
    "training_diag.model",
    "training_diag.sensors",
    "training_diag.probes",
    "training_diag.storage",
    "training_diag.engine",
    "training_diag.kb",
    "training_diag.folding",
    "training_diag.runner",
    "training_diag.dashboard",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports(name):
    module = importlib.import_module(name)
    assert module is not None


def test_version():
    import training_diag

    assert training_diag.__version__
