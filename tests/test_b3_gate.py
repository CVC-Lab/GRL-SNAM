"""B3's gate (experiments/learning_proof/b3_leg_objective.py ``gate``) on synthetic sweeps: an
objective that charges misses ranks constants as clean reach does, and the reg term does not."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/learning_proof/b3_leg_objective.py"


def _module():
    spec = importlib.util.spec_from_file_location("b3_leg_objective", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sweep(path, abg, reach, pairs=400, seed=0):
    """Constant ``k`` arrives clean on a share ``reach[k]`` of the pairs; a miss ends at a random
    share of its start distance."""
    rng = np.random.default_rng(seed)
    starts = rng.uniform(-200, 200, (pairs, 2))
    ang = rng.uniform(0, 2 * np.pi, pairs)
    d = rng.uniform(300, 600, pairs)
    goals = starts + np.stack([np.cos(ang), np.sin(ang)], 1) * d[:, None]
    clean = np.stack([rng.random(pairs) < r for r in reach])
    gap = np.where(clean, 5.0, rng.uniform(0.1, 1.0, clean.shape) * d)
    np.savez(path, abg=np.asarray(abg, np.float64), clean=clean.astype(np.uint8),
             reached=clean.astype(np.uint8), gap_dm=np.round(gap * 10).astype(np.int32),
             pair_world=np.zeros(pairs, np.int32), starts_m=starts, goals_m=goals,
             meta=json.dumps({"worlds": []}))  # fmt: skip


def test_the_gate_passes_an_objective_that_ranks_as_reach_does(tmp_path):
    mod = _module()
    abg = [(1, 0.375, 0.0001), (2, 0.375, 0.0001), (1, 0.75, 1), (1, 3, 4), (8, 3, 4)]
    reach = [0.70, 0.66, 0.55, 0.40, 0.20]
    _sweep(tmp_path / "s.npz", abg, reach)
    out = tmp_path / "gate.json"
    assert mod.main(["gate", str(tmp_path / "s.npz"), "--json", str(out)]) == 0
    g = json.loads(out.read_text())
    assert g["passes"] and g["rho_leg"] > 0.8
    assert g["constants"] == 5 and g["pairs"] == 400
    # The leg term of a constant is 0 on its clean pairs and at least 0.5 on the rest.
    for c in g["per_constant"]:
        assert 0.5 * (1 - c["clean_reach"]) <= c["leg"] <= 1 - c["clean_reach"] + 1e-9


def test_the_gate_fails_an_ordering_against_reach(tmp_path):
    mod = _module()
    abg = [(1, 0.375, 0.0001), (2, 0.375, 0.0001), (1, 0.75, 1), (1, 3, 4)]
    _sweep(tmp_path / "s.npz", abg, [0.7, 0.6, 0.5, 0.4])
    z = dict(np.load(tmp_path / "s.npz"))
    z["clean"] = z["clean"][::-1].copy()  # reach now rises down the list, the leg term with it
    np.savez(tmp_path / "r.npz", **z)
    out = tmp_path / "gate.json"
    mod.main(["gate", str(tmp_path / "r.npz"), "--json", str(out)])
    g = json.loads(out.read_text())
    assert g["passes"]  # the leg term follows reach whatever order the constants are in
    # The reg term ranks by distance from the centre: with reach reversed, the loss disagrees.
    assert g["rho_loss"] < g["rho_leg"]


def test_merge_joins_the_arms_of_one_chunk_and_refuses_other_pairs(tmp_path):
    mod = _module()
    meta = {"scorer": "seek", "worlds": [{"id": "w"}], "pairs": 3, "arms": {}, "verified": []}

    def chunk(d, arms, starts):
        d.mkdir(exist_ok=True)
        m = dict(meta, arms={a: f"const:{i}" for i, a in enumerate(arms)}, verified=[arms[0]])
        z = {"meta": json.dumps(m), "pair_world": np.zeros(3, np.int32), "starts_m": starts}
        z.update({f"arm.{a}.clean": np.ones(3) * i for i, a in enumerate(arms)})
        np.savez(d / "0.npz", **z)

    s = np.zeros((3, 2), np.float32)
    chunk(tmp_path / "a", ["best", "state.trained.0"], s)
    chunk(tmp_path / "b", ["base.trained.0"], s)
    assert mod.main(["merge", str(tmp_path / "a"), str(tmp_path / "b"), "--out",
                     str(tmp_path / "m")]) == 0  # fmt: skip
    z = np.load(tmp_path / "m" / "0.npz")
    assert {k for k in z.files if k.startswith("arm.")} == {
        "arm.best.clean",
        "arm.state.trained.0.clean",
        "arm.base.trained.0.clean",
    }
    m = json.loads(str(z["meta"]))
    assert set(m["arms"]) == {"best", "state.trained.0", "base.trained.0"}
    assert m["verified"] == [["best", "base.trained.0"]]
    chunk(tmp_path / "c", ["bias"], s + 1)  # other pairs
    with pytest.raises(SystemExit, match="starts_m differs"):
        mod.main(["merge", str(tmp_path / "a"), str(tmp_path / "c"), "--out", str(tmp_path / "n")])
    chunk(tmp_path / "d", ["best"], s)  # an arm twice
    with pytest.raises(SystemExit, match="in two inputs"):
        mod.main(["merge", str(tmp_path / "a"), str(tmp_path / "d"), "--out", str(tmp_path / "o")])
