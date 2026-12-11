"""B2's report (``experiments/learning_proof/b2_family_training.py``): the three-level bootstrap
(training seeds, then each family's worlds, then each drawn world's pairs) on synthetic
differences, where the answer is known."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = (
    Path(__file__).resolve().parents[1] / "experiments" / "learning_proof" / "b2_family_training.py"
)


def _mod():
    spec = importlib.util.spec_from_file_location("b2_family_training", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _layout(families=3, worlds=20, pairs=16):
    pw = np.repeat(np.arange(families * worlds), pairs)
    wf = np.repeat(np.arange(families), worlds)
    return pw, wf


def test_a_constant_difference_has_no_width():
    b2 = _mod()
    pw, wf = _layout()
    d = np.full((4, len(pw)), 0.25)
    boots = b2.nested_boot(d, pw, wf, n_boot=200, seed=0)
    assert np.allclose(boots, 0.25)


def test_the_interval_carries_the_worlds_not_only_the_pairs():
    """Each world has its own effect (+1 or -1 on all its pairs): the pairs alone would give a
    narrow interval around the mean; resampling the worlds gives the right, wide one."""
    b2 = _mod()
    pw, wf = _layout(families=2, worlds=30, pairs=50)
    rng = np.random.default_rng(1)
    effect = rng.choice([-1.0, 1.0], size=60)
    d = effect[pw][None, :].repeat(3, 0)
    boots = b2.nested_boot(d, pw, wf, n_boot=2000, seed=2)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se_worlds = effect.std() / np.sqrt(60)
    assert lo < d.mean() < hi
    assert (hi - lo) > 2.5 * se_worlds  # about 4 standard errors over worlds, not over pairs


def test_a_family_restricts_the_draw_to_its_worlds():
    b2 = _mod()
    pw, wf = _layout(families=2, worlds=10, pairs=8)
    d = np.where(wf[pw] == 0, 1.0, 0.0)[None, :]
    assert np.allclose(b2.nested_boot(d, pw, wf, n_boot=50, seed=0, families={0}), 1.0)
    assert np.allclose(b2.nested_boot(d, pw, wf, n_boot=50, seed=0, families={1}), 0.0)
    assert np.allclose(b2.nested_boot(d, pw, wf, n_boot=50, seed=0), 0.5)  # equal family weight
