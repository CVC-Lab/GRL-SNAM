"""GRL-SNAM's scored episodes as libcvc run logs and a run collection (``grl_snam.learning.nav_runs``,
``b2_family_training.py score --run-log`` and ``runs-index``).

libcvc's run-collection reader opens ``cvc.nav.runs/1`` indexes, and its scrubber replays
``cvc.nav.run_log/v1`` logs (``docs/NAV_LAB.md`` in libcvc). The synthetic tests need no pycvc. The
end-to-end test makes two toy generated worlds and needs a pycvc with the world identity. It
reads the logs back with libcvc's reader (``pycvc.nav_run_log_read``, in every release since the
run log), and the collection with RC1's ``pycvc.nav_runs_episodes`` when this pycvc has it.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import grl_snam.sdf_nav as sdf_nav
from grl_snam import worlds as W
from grl_snam.learning import nav_runs
from grl_snam.learning.arms import constant_coef_mlp
from grl_snam.tools import sdf_eval

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/learning_proof/b2_family_training.py"
MPU = 20.0
DRIVE = dict(rr=3.0 / MPU, d_hat=0.35, dt=0.06, vmax=0.9, nsub=3, ticks=90, reach_tol=15.0 / MPU,
             carrot=36.0 / MPU)  # fmt: skip


def _pycvc():
    try:
        import pycvc
    except ImportError:
        return None
    return pycvc


def _has(name):
    p = _pycvc()
    return p is not None and hasattr(p, name)


def _script():
    spec = importlib.util.spec_from_file_location("b2_family_training", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scene(seed=0, n=96, half=144.0):
    rng = np.random.default_rng(seed)
    occ = np.zeros((n, n), bool)
    for _ in range(n * n // 110):
        w, h = rng.integers(4, 12, 2)
        x, y = rng.integers(0, n - 12, 2)
        occ[y : y + h, x : x + w] = True
    bounds = (-half, -half, half, half)
    phi, nx, ny = sdf_nav.build_sdf(occ, bounds, 1.0 / MPU)
    field = sdf_nav.SDFField(phi, nx, ny, bounds, (0.0, 0.0), 1.0 / MPU)
    sc = sdf_eval.SdfScene(field, phi, list(bounds), [0.0, 0.0], 1.0 / MPU, 0.9 * half)
    pool = sdf_eval.free_pool(sc, DRIVE["rr"])
    s = torch.from_numpy(np.ascontiguousarray(pool[rng.integers(0, len(pool), 6)]))
    g = torch.from_numpy(np.ascontiguousarray(pool[rng.integers(0, len(pool), 6)]))
    return sc, s, g


def test_on_tick_sees_every_tick_and_changes_nothing():
    sc, s, g = _scene(1)
    model = sdf_nav.CoefMLP(in_dim=9, use_state=True).eval()
    with torch.no_grad():
        a = sdf_eval.seek_drive(model, sc, s, g, **DRIVE)
        seen = []
        b = sdf_eval.seek_drive(model, sc, s, g, on_tick=lambda d: seen.append(d["t"]), **DRIVE)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert seen == list(range(1, len(seen) + 1)) and 0 < len(seen) <= DRIVE["ticks"]


def _write_log(path, sc, s, g, models):
    b2 = _script()
    from grl_snam.tools.coef_eval import pen_threshold

    n = len(s)
    rec = b2.SeekRecorder(list(range(len(models))), n, 4, scene=sc, starts=s, goals=g,
                          rr=DRIVE["rr"], pen_at=pen_threshold(DRIVE["rr"]))  # fmt: skip
    ws = type("WS", (), {"digest": "d" * 64, "info": {"blocked": 0.25}, "scene": sc})()
    w = W.World("ab" * 32, "cd" * 32, 7)
    got = b2.seek_arms(models, ws, s, g, DRIVE, on_tick=rec)
    names = [f"a{k}" for k in range(len(models))]
    b2.write_seek_log(path, rec, names=names, specs={n_: "const:1,0.375,0.0001" for n_ in names},
                      got=got, arm_index=list(range(len(models))), w=w, ws=ws,
                      spec_text='{"seed":7}', split_id="ef" * 32, family_name_="toy", drive=DRIVE,
                      pair_seed=777, pairs_total=n)  # fmt: skip
    return rec, got


def test_a_run_log_is_libcvc_s_format(tmp_path):
    sc, s, g = _scene(2)
    models = [constant_coef_mlp((1.0, 0.375, 0.0001)), sdf_nav.CoefMLP().eval()]
    path = tmp_path / "w.cvcrun"
    rec, got = _write_log(path, sc, s, g, models)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    h = lines[0]
    assert h["schema"] == nav_runs.RUN_LOG_SCHEMA and h["seed"] == 777 and h["agents"] == 4
    assert h["world"]["world.id"] == "ab" * 32 and h["world"]["world.member"] == 7
    assert h["columns"]["agent"] == list(nav_runs.SEEK_AGENT_COLUMNS)
    assert [a["name"] for a in h["arms"]] == ["a0", "a1"]
    assert "leg" in lines[1] and "end" in lines[-1] and "leg_end" in lines[-2]
    ticks = [x for x in lines if "tick" in x and "agent" in x]
    assert len(ticks) == len(rec.ticks) and ticks[0]["tick"] == 1
    end = lines[-1]["end"]["nav_stats"]
    for j, st in enumerate(end):
        assert st["n_vehicles"] == 4 and st["arrived"] == int(got[j]["reached"][:4].sum())
    # The last tick's positions are the drive's own end, to the float32 written.
    x = np.array([[a[i][0] for i in range(4)] for a in ticks[-1]["agent"]], np.float32)
    o = np.stack([got[j]["gap_m"][:4] for j in range(2)])
    gap = np.hypot(x - rec.goals[None, :, 0],
                   np.array([[a[i][1] for i in range(4)] for a in ticks[-1]["agent"]])
                   - rec.goals[None, :, 1])  # fmt: skip
    np.testing.assert_allclose(gap, o, atol=1e-2)


@pytest.mark.skipif(not _has("nav_run_log_read"), reason="needs pycvc's run log reader")
def test_libcvc_reads_a_run_log_back_exactly(tmp_path):
    pycvc = _pycvc()
    sc, s, g = _scene(3)
    path = tmp_path / "w.cvcrun"
    rec, _ = _write_log(path, sc, s, g, [constant_coef_mlp((1.0, 0.375, 0.0001))])
    log = pycvc.nav_run_log_read(str(path))
    assert pycvc.nav_run_log_ticks(log) == len(rec.ticks)
    h = json.loads(pycvc.nav_run_log_header(log))
    assert h["seed"] == 777 and h["world"]["world.id"] == "ab" * 32
    arr = pycvc.nav_run_log_arrays(log)
    want = np.stack(rec.ticks)  # [T, arms, agents, columns]
    for c, name in enumerate(nav_runs.SEEK_AGENT_COLUMNS):
        got = np.asarray(arr[name], np.float64).astype(np.float32)
        np.testing.assert_array_equal(got, want[..., c], err_msg=name)


# --------------------------------------------------------------------------- end to end

needs_worlds = pytest.mark.skipif(not W.available(), reason="needs a pycvc with the world identity")


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """A family of 600 m worlds with few trees, its split (test role: members 20-21) beside it."""
    import pycvc

    d = tmp_path_factory.mktemp("fam")
    version = json.loads(pycvc.world_spec({}))["generator"]["version"]
    fam = {"format": "cvc.world_family/1",
           "generator": {"name": "generated_world", "version": version},
           "base": {"half_m": 300, "city": "none", "edge": "wall", "buildings": 0, "trees": 10,
                    "rocks": 4, "water_level_m": 0},
           "ranges": {"amp_m": {"step": [30, 40, 10]}}, "seeds": [1, 99]}  # fmt: skip
    text = json.dumps(fam)
    (d / "toy.family.json").write_text(text)
    split = {"format": "cvc.world_split/1", "family": pycvc.world_family_id(text),
             "roles": {"train": [[1, 3]], "test": [[20, 21]]}}  # fmt: skip
    (d / "toy.split.json").write_text(json.dumps(split))
    return d


@needs_worlds
def test_score_writes_run_logs_and_runs_index_lists_them(toy, tmp_path):
    b2 = _script()
    torch.manual_seed(0)
    net = tmp_path / "base" / "seed0"
    net.mkdir(parents=True)
    torch.save({"model_state_dict": sdf_nav.CoefMLP().state_dict(), "meta": {}},
               net / "coef_sdf.best_heldout.pt")  # fmt: skip
    (net / "history.jsonl").write_text(json.dumps({"kind": "header", "steps": 10}) + "\n"
                                       + json.dumps({"kind": "end", "best_step": 0}) + "\n")  # fmt: skip
    col = tmp_path / "col"
    split = str(toy / "toy.split.json")
    common = ["--split", split, "--scorer", "seek", "--chunk", "0", "--chunks", "1", "--pairs", "4",
              "--ticks", "80", "--cache", str(tmp_path / "cache"), "--arm",
              "best=const:1,0.375,0.0001", "--arm", "bias=const:1,3,4", "--arm",
              f"base.trained.0={net / 'coef_sdf.best_heldout.pt'}"]  # fmt: skip
    assert b2.main(["score", *common, "--out", str(tmp_path / "all" / "0.npz")]) == 0
    assert b2.main(["score", *common, "--run-log", str(col / "logs"), "--log-worlds", "1",
                    "--log-pairs", "2", "--only-logged", "--log-arm", "best", "--log-arm",
                    "base.*", "--check", str(tmp_path / "all"),
                    "--out", str(tmp_path / "logged" / "0.npz")]) == 0  # fmt: skip
    logs = sorted((col / "logs").glob("*.cvcrun"))
    assert len(logs) == 1
    h = json.loads(logs[0].open().readline())
    assert [a["name"] for a in h["arms"]] == ["best", "base.trained.0"]
    assert h["world"]["world.role"] == "test" and h["world"]["world.member"] in (20, 21)
    assert b2.main(["runs-index", "--split", split, "--seek", str(tmp_path / "all"), "--logs",
                    str(col / "logs"), "--runs", str(tmp_path), "--arm", "*", "--all",
                    "--out", str(col)]) == 0  # fmt: skip
    rows = [json.loads(x) for x in (col / "index.jsonl").read_text().splitlines()]
    assert rows[0]["schema"] == nav_runs.RUNS_SCHEMA
    assert rows[0]["worlds"]["families"] == ["families/toy.family.json"]
    tr = [r["training"] for r in rows if "training" in r]
    ep = [r["episode"] for r in rows if "episode" in r]
    assert [t["id"] for t in tr] == ["base.0"] and tr[0]["pick"] == 0
    assert len(ep) == 2 * 4 * 3  # worlds x pairs x arms
    logged = [e for e in ep if "log" in e]
    assert len(logged) == 2 * 2 and {e["policy"] for e in logged} == {"best", "base.trained.0"}
    assert all(e["world"] == h["world"]["world.id"] for e in logged)
    base = [e for e in ep if e["policy"] == "base.trained.0"]
    assert all(e["training"] == "base.0" and e["checkpoint"] == 0 for e in base)
    if _has("nav_run_log_read"):
        pycvc = _pycvc()
        log = pycvc.nav_run_log_read(str(logs[0]))
        arr = pycvc.nav_run_log_arrays(log)
        for e in logged:  # the log's last tick reached what the index says
            assert arr["reached"][-1, e["arm"], e["agent"]] == e["metrics"]["reach"]
    if _has("nav_runs_episodes"):
        pycvc = _pycvc()
        got = pycvc.nav_runs_episodes([str(col)], "")
        assert len(got) == len(ep)
        assert all(r["world.resolved"] == 1 for r in got)
        assert not pycvc.nav_runs_notes([str(col)])
