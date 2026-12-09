"""B0's report (experiments/learning_proof/family_headroom.py) on synthetic sweeps: families that
want different constants show headroom, and families that want the same one show none."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/learning_proof/family_headroom.py"


def _module():
    spec = importlib.util.spec_from_file_location("family_headroom", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sweep(path, best_of: dict, worlds=8, pairs=16, seed=0):
    """A sweep whose family ``f`` reaches 90% with constant ``best_of[f]`` and 40% with the rest."""
    fh = _module()
    abg = np.array([fh.PROBES[0], (4.0, 0.75, 1.0), fh.PROBES[1]], np.float64)
    rng = np.random.default_rng(seed)
    rows, pw, recs = [], [], []
    for f, k_best in best_of.items():
        for w in range(worlds):
            p = np.where(np.arange(len(abg))[:, None] == k_best, 0.9, 0.4)
            rows.append((rng.random((len(abg), pairs)) < p).astype(np.uint8))
            pw.append(np.full(pairs, len(recs), np.int32))
            recs.append({"id": f"{f}{w:062d}", "family_name": f, "blocked": 0.1, "index": w})
    clean = np.concatenate(rows, 1)
    gap = np.where(clean == 1, 0, 1000).astype(np.uint16)
    meta = {"role": "validation", "seed": seed, "worlds_per_family": worlds,
            "pairs_per_world": pairs, "drive": {}, "splits": {}, "worlds": recs,
            "probes": [list(p) for p in fh.PROBES], "probe_eps": fh.PROBE_EPS}  # fmt: skip
    n = clean.shape[1]
    np.savez_compressed(
        path, abg=abg, clean=clean, reached=clean, gap_dm=gap,
        probe_clean=np.concatenate([clean[[0, 0]], clean[[2, 2]]]),
        probe_gap_dm=np.zeros((4, n), np.uint16), pair_world=np.concatenate(pw),
        starts_m=np.zeros((n, 2), np.float32), goals_m=np.zeros((n, 2), np.float32),
        meta=json.dumps(meta),
    )  # fmt: skip
    return path


def _report(tmp_path, npz):
    out = tmp_path / "report.json"
    rc = _module().main(["report", str(npz), "--halvings", "60", "--boot", "60",
                         "--world-reps", "5", "--json", str(out)])  # fmt: skip
    assert rc == 0
    return json.loads(out.read_text())


def test_families_that_want_different_constants_have_headroom(tmp_path):
    r = _report(tmp_path, _sweep(tmp_path / "s.npz", {"a": 0, "b": 2}))
    fams = {f["family"]: f for f in r["families"]}
    assert fams["a"]["family_best"] == "(2, 0.375, 0.0001)"
    assert fams["b"]["family_best"] == "(1, 3, 4)"
    # One single constant serves one family well and the other at 40%: one of them has ~50 points.
    assert max(f["headroom"] for f in fams.values()) > 0.3
    # The single constant goes to one family's best on some halvings and the other's on the rest,
    # so neither family's interval clears 0 alone; the mean over the families does.
    assert not r["passes_family"]
    assert r["passes_pooled"] and r["passes"]
    # Each pick, made on half the worlds, is the family's pick on all of them.
    assert all(f["family_pick_share"] > 0.95 for f in fams.values())


def test_families_that_want_the_same_constant_have_none(tmp_path):
    r = _report(tmp_path, _sweep(tmp_path / "s.npz", {"a": 1, "b": 1}))
    for f in r["families"]:
        assert f["family_best"] == f["global_best"] == "(4, 0.75, 1)"
        assert f["headroom"] == 0.0 and f["ci"] == [0.0, 0.0]
        assert not f["passes"]
    assert r["pooled_headroom"] == 0.0
    assert not r["passes"]


def test_the_probes_flip_count(tmp_path):
    r = _report(tmp_path, _sweep(tmp_path / "s.npz", {"a": 0, "b": 0}))
    probes = {p["constant"]: p for p in r["chaos"]["probes"]}
    assert probes["(2, 0.375, 0.0001)"]["up_vs_down"] == 0.0
    assert probes["(1, 3, 4)"]["base_vs_up"] == 0.0
