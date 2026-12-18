"""The tests: block of material.ari, the Ariadne document whose verbs only GRL-SNAM registers.

material.ari requires run-scenario and run-swarm, which the port (grl_snam/ariadne/material.py)
registers and the stock hosts (ari, arigl) lack, so ``ari test`` can't load it. Its tests run on
pycvc's Python Host instead, with both verbs stubbed (tests/ariadne/pyhost_run.py), one pytest
case each. The other documents' tests run on the stock hosts: tests/ariadne/run.sh, CI's
ariadne-documents job. Skips without pycvc's Python Host.
"""

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "grl_snam" / "ariadne" / "docs" / "material.ari"


def _runner():
    spec = importlib.util.spec_from_file_location("pyhost_run", HERE / "ariadne" / "pyhost_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = _runner()
TESTS, REQUIRES, BUTTONS = run.read_document(DOC)


def _host():
    try:
        host = run._host_class()
    except (ImportError, AttributeError) as e:
        pytest.skip(f"pycvc has no Python Host (pycvc.ari): {e}")
    if not all(hasattr(host, a) for a in ("has_function", "async_function", "run_program")):
        pytest.skip("this pycvc's Python Host predates has_function / async_function")
    return host


def test_material_has_tests_and_requires_the_ports_verbs():
    assert TESTS, "material.ari has no tests: block"
    assert ("run-scenario", False) in REQUIRES and ("run-swarm", False) in REQUIRES
    assert [label for label, _ in BUTTONS] == ["Run again", "Run again"]
    assert all("(try (run-" in on for _, on in BUTTONS), "Run again catches a failed run"


@pytest.mark.parametrize("name", sorted(TESTS))
def test_material_document(name):
    _host()
    why = run.run_test(
        DOC, name, TESTS[name], REQUIRES, BUTTONS, mode="headless", component_paths=[],
        timeout=run.TIMEOUT,
    )  # fmt: skip
    assert why == "", why
