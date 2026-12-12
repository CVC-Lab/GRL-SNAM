"""Training and scoring on generated worlds named by id (``grl-snam train --worlds``).

libcvc names a generated world by its spec's SHA-256 and checks one by its digest; a family
draws worlds from a seed range and a split says which play which role. The fixture is a toy
split over two families of small worlds (400 m across, made in about 0.3 s each): family A's
members 1-3 train, two of family B's (listed by id, their specs in a registry) validate, and
A's members 10-11 and one of B's are the test role. Nothing is hard-coded: every id is computed
by the pycvc under test, so a generator version that moves the worlds moves nothing here.

The tests that make worlds need a pycvc with the world identity (libcvc's WI1 and WI4); the
bootstrap and the scrub's world check are plain Python and run everywhere.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from grl_snam import worlds as W
from grl_snam.ariadne import scrub
from grl_snam.learning import arms as arms_mod
from grl_snam.learning import report, stats

needs_worlds = pytest.mark.skipif(
    not W.available(), reason="needs a pycvc with libcvc's world identity (WI1, WI4)"
)

#: Small and quick: worlds 400 m across, legs 40-80 m, a 5 m arrival.
TOY = dict(pair_m=(40.0, 80.0), reach_m=5.0, cell_m=2.0)
RUN = dict(steps=4, batch=8, horizon=8, threads=1, device="cpu", log_every=1000, seed=0)


def _family(base, ranges):
    import pycvc

    version = json.loads(pycvc.world_spec({}))["generator"]["version"]
    return {"format": "cvc.world_family/1",
            "generator": {"name": "generated_world", "version": version},
            "base": {"half_m": 200, "trees": 20, "rocks": 5, "tree_gen": 2, **base},
            "ranges": ranges, "seeds": [1, 50]}  # fmt: skip


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The two-family split, its families and registry beside it, and each role's ids."""
    import pycvc

    d = tmp_path_factory.mktemp("split")
    fa = _family({}, {"buildings": {"int": [20, 40]}, "amp_m": {"step": [5, 15, 5]}})
    fb = _family({"buildings": 4}, {"amp_m": {"step": [20, 30, 5]}})
    ta, tb = json.dumps(fa), json.dumps(fb)
    (d / "family_a.json").write_text(ta)
    (d / "family_b.json").write_text(tb)
    b_specs = {i: pycvc.world_family_member(tb, i) for i in (1, 2, 5)}
    b_ids = {i: pycvc.world_id(s) for i, s in b_specs.items()}
    (d / "worlds.jsonl").write_text("\n".join(b_specs.values()) + "\n")
    split = {"format": "cvc.world_split/1", "family": pycvc.world_family_id(ta),
             "roles": {"train": [[1, 3]], "validation": [b_ids[1], b_ids[2]],
                       "test": [[10, 11], b_ids[5]]}}  # fmt: skip
    (d / "split.json").write_text(json.dumps(split))
    return {"dir": d, "split": str(d / "split.json"), "a": pycvc.world_family_id(ta),
            "b": pycvc.world_family_id(tb),
            "train": list(pycvc.world_family_member_ids(ta, 1, 3)),
            "validation": [b_ids[1], b_ids[2]],
            "test": list(pycvc.world_family_member_ids(ta, 10, 11)) + [b_ids[5]]}  # fmt: skip


@pytest.fixture(scope="module")
def trained(toy, tmp_path_factory):
    """A few steps on the train role, picked on the validation role, with every instrument."""
    from grl_snam.tools.train import WorldsCfg, train_sdf

    out = tmp_path_factory.mktemp("run")
    cfg = WorldsCfg(toy["split"], validation_role="validation", cache=str(out / "cache"), **TOY)
    train_sdf(None, str(out / "coef_sdf.pt"), worlds=cfg, history=str(out / "history.jsonl"),
              checkpoint_every=2, val_pairs=8, val_ticks=40, **RUN)  # fmt: skip
    return out


def _records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- the split


@needs_worlds
def test_a_role_names_its_worlds_and_their_families(toy):
    split = W.Split(toy["split"])
    train, val, test = (split.role(r) for r in ("train", "validation", "test"))
    assert train.ids == toy["train"] and val.ids == toy["validation"]
    assert sorted(test.ids) == sorted(toy["test"])
    assert {w.family for w in train.worlds} == {toy["a"]}
    # Listed by id, B's worlds are known as B's (the member at the spec's seed has the id).
    assert {w.family for w in val.worlds} == {toy["b"]}
    assert [w.index for w in val.worlds] == [1, 2]
    assert train.record()["split"] == split.id and train.record()["family"] == toy["a"]


@needs_worlds
def test_a_listed_world_needs_its_spec(toy, tmp_path):
    for f in ("split.json", "family_a.json", "family_b.json"):
        shutil.copy(toy["dir"] / f, tmp_path / f)
    split = W.Split(tmp_path / "split.json")  # no worlds.jsonl beside it
    w = split.role("validation").worlds[0]
    with pytest.raises(ValueError, match="--registry"):
        split.spec(w)


# --------------------------------------------------------------------------- training


@needs_worlds
def test_a_two_family_toy_split_trains(trained):
    import torch

    for name in ("coef_sdf.pt", "coef_sdf.best_heldout.pt", "coef_sdf.step000000.pt",
                 "coef_sdf.step000004.pt"):  # fmt: skip
        assert (trained / name).is_file(), name
    meta = torch.load(trained / "coef_sdf.pt", weights_only=False)["meta"]
    assert meta["sdf_npz"] is None
    assert meta["metres_per_unit"] == pytest.approx(20.0)  # the worlds are in metres, not rescaled
    assert meta["objective"]["reach_tol_m"] == pytest.approx(TOY["reach_m"])
    recs = _records(trained / "history.jsonl")
    held = [r["heldout"] for r in recs if r["kind"] == "checkpoint"]
    assert held and all("clean_reach" in h and "obj_loss" in h for h in held)
    assert recs[-1]["kind"] == "end" and recs[-1]["best_step"] is not None


@needs_worlds
def test_the_history_and_every_checkpoint_name_the_world_ids(toy, trained):
    import torch

    hdr = _records(trained / "history.jsonl")[0]
    w = hdr["worlds"]
    assert w["family"] == toy["a"] and w["split"] == W.Split(toy["split"]).id
    assert w["train"]["role"] == "train" and w["validation"]["role"] == "validation"
    assert set(w["train"]["ids"]) <= set(toy["train"]) and w["train"]["count"] == 3
    assert w["validation"]["ids"] == toy["validation"]
    assert {w["families"][i] for i in w["validation"]["ids"]} == {toy["b"]}
    assert set(w["digests"]) == set(w["train"]["ids"]) | set(w["validation"]["ids"])
    assert all(len(d) == 64 for d in w["digests"].values())
    for p in trained.glob("coef_sdf*.pt"):
        assert torch.load(p, weights_only=False)["meta"]["worlds"] == w, p.name
    # Each checkpoint's held-out numbers, per validation world, by its short id.
    ck = [r for r in _records(trained / "history.jsonl") if r["kind"] == "checkpoint"]
    assert all(set(r["per_world"]) == {W.short(i) for i in toy["validation"]} for r in ck)


@needs_worlds
def test_no_validation_world_is_drawn_for_training(toy, trained):
    recs = _records(trained / "history.jsonl")
    drawn = {r["world"] for r in recs if r["kind"] == "step"}
    assert drawn and drawn <= {W.short(i) for i in toy["train"]}
    assert not drawn & {W.short(i) for i in toy["validation"]}
    # The draw over many steps, as the trainer makes it, never leaves the training role.
    from grl_snam.tools.train import WorldsCfg, _WorldTasks

    cfg = WorldsCfg(toy["split"], validation_role="validation", keep=1, **TOY)
    tasks = _WorldTasks(cfg, steps=500, seed=3, val_seed=0, scale=0.05, rr=0.15,
                        device="cpu", log=lambda *_: None)  # fmt: skip
    ids = {tasks.train.worlds[i].id for i in tasks.order}
    assert ids == set(toy["train"]) and not ids & set(toy["validation"])
    # --world-steps: each drawn world for k steps in a row.
    cfg = WorldsCfg(toy["split"], keep=1, world_steps=7, **TOY)
    tasks = _WorldTasks(cfg, steps=50, seed=3, val_seed=0, scale=0.05, rr=0.15,
                        device="cpu", log=lambda *_: None)  # fmt: skip
    assert len(tasks.order) == 50 and all(
        (tasks.order[i : i + 7] == tasks.order[i]).all() for i in range(0, 50, 7)
    )
    assert tasks.record()["world_steps"] == 7


@needs_worlds
def test_the_leg_objective_trains_by_evolution_strategies(toy, tmp_path):
    """``objective="leg"`` (docs/learning-validation.md §14): each step draws its own worlds from
    the training role, drives a population of perturbed nets on the same pairs there, and the
    held-out record carries the leg objective's terms beside the task objective's."""
    import torch

    from grl_snam.tools.train import WorldsCfg, train_sdf
    from grl_snam.tools.train_leg import EsCfg

    cfg = WorldsCfg(toy["split"], validation_role="validation", cache=str(tmp_path / "cache"),
                    **TOY)  # fmt: skip
    out = tmp_path / "leg.pt"
    train_sdf(None, str(out), worlds=cfg, history=str(tmp_path / "h.jsonl"), checkpoint_every=2,
              val_pairs=8, val_ticks=40, objective="leg", leg_ticks=60, state_inputs=True,
              es=EsCfg(pairs=2, sigma=0.05, worlds=2, legs=3, device="cpu"),
              init_bias=(1.0, 0.375, 0.0001), reg_centre=(1.0, 0.375, 0.0001), steps=3,
              threads=1, device="cpu", log_every=1000, seed=0)  # fmt: skip
    meta = torch.load(out, weights_only=False)["meta"]
    obj = meta["objective"]
    assert obj["kind"] == "leg" and obj["ticks"] == 60 and obj["es"]["pairs"] == 2
    assert obj["reg_centre"] == [1.0, 0.375, 0.0001] and meta["worlds"]["step_worlds"] == 2
    recs = _records(tmp_path / "h.jsonl")
    steps = [r for r in recs if r["kind"] == "step"]
    train_ids = {W.short(i) for i in toy["train"]}
    assert len(steps) == 3
    assert all(len(set(r["worlds"])) == 2 and set(r["worlds"]) <= train_ids for r in steps)
    assert all(set(r["terms"]) == {"loss", "leg", "reg"} for r in steps)
    held = [r["heldout"] for r in recs if r["kind"] == "checkpoint"]
    assert held and all({"obj_loss", "obj_leg", "obj_reg", "task_goal", "clean_reach"} <= set(h)
                        for h in held)  # fmt: skip
    first = torch.load(tmp_path / "leg.step000000.pt", weights_only=False)["model_state_dict"]
    last = torch.load(out, weights_only=False)["model_state_dict"]
    assert not torch.equal(first["net.0.weight"], last["net.0.weight"])  # it took steps
    with pytest.raises(ValueError, match="leg objective's"):
        train_sdf(None, str(tmp_path / "x.pt"), worlds=cfg, es=EsCfg(), steps=1)


@needs_worlds
def test_a_role_cannot_validate_itself(toy, tmp_path):
    from grl_snam.tools.train import WorldsCfg, train_sdf

    cfg = WorldsCfg(toy["split"], validation_role="train", **TOY)
    with pytest.raises(ValueError, match="validation role is the training role"):
        train_sdf(None, str(tmp_path / "x.pt"), worlds=cfg, **RUN)
    with pytest.raises(ValueError, match="held out by world"):
        train_sdf(None, str(tmp_path / "x.pt"), worlds=WorldsCfg(toy["split"], **TOY),
                  val_frac=0.25, **RUN)  # fmt: skip


@needs_worlds
def test_a_world_is_made_once_and_kept_by_its_id(toy, tmp_path):
    split = W.Split(toy["split"])
    w = split.role("train").worlds[0]
    made = W.WorldScenes(split, cache=tmp_path, log=lambda *_: None)
    a = made(w)
    again = W.WorldScenes(split, cache=tmp_path, log=lambda *_: None)
    b = again(w)
    assert made.made == 1 and again.made == 0  # the second reads the first's file
    assert a.digest == b.digest and np.array_equal(a.scene.phi, b.scene.phi)
    assert list(tmp_path.glob(f"{w.id}.*.npz"))


@needs_worlds
def test_cli_train_takes_worlds(toy, tmp_path):
    from click.testing import CliRunner

    from grl_snam.cli import main

    out = tmp_path / "c.pt"
    r = CliRunner().invoke(main, ["train", "--worlds", toy["split"], "--steps", "2", "--batch", "4",
                                  "--threads", "1", "--device", "cpu", "--pair-m", "40,80",
                                  "--reach-m", "5", "--world-cache", "none", "-o", str(out)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert out.is_file()
    r = CliRunner().invoke(main, ["train", "--steps", "2"])
    assert r.exit_code != 0 and "one of them" in r.output


@needs_worlds
def test_several_splits_train_as_one_role(toy, tmp_path):
    """Two splits (one a family) read as one: the training role is each split's in turn (the
    first ``train_worlds`` of each), validation draws ``val_worlds`` of each, and the stacked
    validation drive scores each world as its drive alone does."""
    import pycvc
    import torch

    from grl_snam.tools import sdf_eval
    from grl_snam.tools.train import WorldsCfg, train_sdf

    d = Path(toy["dir"])
    b_split = d / "split_b.json"
    b_split.write_text(json.dumps({"format": "cvc.world_split/1", "family": toy["b"],
                                   "roles": {"train": [[10, 13]], "validation": [[20, 21]],
                                             "test": [[30, 30]]}}))  # fmt: skip
    try:
        both = W.read_splits([toy["split"], str(b_split)])
        assert isinstance(both, W.SplitSet) and both.family_id == [toy["a"], toy["b"]]
        tb = (d / "family_b.json").read_text()
        b_train = list(pycvc.world_family_member_ids(tb, 10, 13))
        assert both.role("train").ids == toy["train"] + b_train
        assert both.role("train", first=2).ids == toy["train"][:2] + b_train[:2]
        out = tmp_path / "run"
        cfg = WorldsCfg((toy["split"], str(b_split)), validation_role="validation",
                        train_worlds=2, val_worlds=1, cache=str(out / "cache"), **TOY)  # fmt: skip
        train_sdf(None, str(out / "coef_sdf.pt"), worlds=cfg, history=str(out / "history.jsonl"),
                  checkpoint_every=2, val_pairs=6, val_ticks=40, **RUN)  # fmt: skip
        hdr = _records(out / "history.jsonl")[0]
        w = hdr["worlds"]
        assert w["split"] == both.id and w["family"] == [toy["a"], toy["b"]]
        assert w["train"]["pool"] == 4 and w["train_worlds"] == 2
        assert set(w["train"]["ids"]) <= set(toy["train"][:2] + b_train[:2])
        val_ids = w["validation"]["ids"]
        assert len(val_ids) == 2 and {w["families"][i] for i in val_ids} == {toy["b"]}
        # The first checkpoint's per-world reach is each world's own drive's.
        ck = [r for r in _records(out / "history.jsonl") if r["kind"] == "checkpoint"][0]
        from grl_snam.tools.scorecard_eval import load_model

        model = load_model(str(out / "coef_sdf.step000000.pt"))
        meta = torch.load(out / "coef_sdf.pt", weights_only=False)["meta"]
        scenes = W.WorldScenes(both, cache=str(out / "cache"), rr=meta["rr"], log=lambda *_: None)
        val = {x.id: x for x in both.role("validation").worlds}
        for wid, n in zip(val_ids, W.split_pairs(6, 2), strict=True):
            ws = scenes(val[wid])
            s, g = W.world_pairs(ws, n, 0, rr=meta["rr"], pair_m=TOY["pair_m"])
            dr = sdf_eval.seek_drive(model, ws.scene, s, g, rr=meta["rr"], d_hat=meta["d_hat"],
                                     dt=meta["dt"], vmax=meta["vmax"], nsub=meta["nsub"],
                                     ticks=40, reach_tol=TOY["reach_m"] * meta["scale"])  # fmt: skip
            got = ck["per_world"][W.short(wid)]
            assert got["reach"] == float(dr["reached"].mean())
            assert got["pairs"] == n
    finally:
        b_split.unlink()


# --------------------------------------------------------------------------- scoring


@pytest.fixture(scope="module")
def table(toy, trained, tmp_path_factory):
    from grl_snam.tools import arms_eval

    out = tmp_path_factory.mktemp("arms") / "worlds.arms.json"
    rc = arms_eval.main(["--cases", "worlds,objective-worlds", "--worlds", toy["split"],
                         "--role", "test", "--arm", f"trained={trained / 'coef_sdf.best_heldout.pt'}",
                         "--arm", f"untrained={trained / 'coef_sdf.step000000.pt'}",
                         "--arm", "constant=const:bias", "--pairs-per-world", "4",
                         "--drive-ticks", "40", "--pair-m", "40,80", "--reach-m", "5",
                         "--boot", "200", "--out", str(out)])  # fmt: skip
    assert rc == 0
    return json.loads(out.read_text())


@needs_worlds
def test_arms_eval_records_the_world_of_every_pair(toy, table):
    for res in table["results"]:
        worlds = res["worlds"]
        assert {r["id"] for r in worlds.values()} == set(toy["test"])
        assert {r["family"] for r in worlds.values()} == {toy["a"], toy["b"]}
        assert all(len(r["digest"]) == 64 and r["pairs"] == 4 for r in worlds.values())
        assert len(res["seeds"]) == 12
        assert {arms_mod.unit_world(u) for u in res["seeds"]} == set(worlds)


@needs_worlds
def test_learn_report_breaks_the_claims_down_by_world_and_family(toy, trained, table):
    from grl_snam.learning import load

    rep = report.report(load([str(trained / "history.jsonl")]), table, n_boot=200)
    world_claims = [c for c in rep["claims"] if c["evidence"].get("worlds")]
    assert world_claims
    for c in world_claims:
        b = c["evidence"]["worlds"]
        assert set(b["per_world"]) == {W.short(i) for i in toy["test"]}
        assert set(b["per_family"]) == {toy["a"], toy["b"]}
        assert b["per_family"][toy["a"]]["worlds"] == 2 and b["per_family"][toy["b"]]["worlds"] == 1
    text = report.format_claims(rep)
    assert f"family {toy['b'][:12]}" in text and f"world {W.short(toy['test'][0])}" not in text
    assert f"world {W.short(toy['test'][0])}" in report.format_claims(rep, by_world=True)


@needs_worlds
def test_a_sealed_set_opens_once_with_its_own_pairs(toy, trained, tmp_path):
    import pycvc

    from grl_snam.tools import arms_eval

    wid = toy["test"][0]
    spec = json.loads(W.Split(toy["split"]).spec(W.Split(toy["split"]).role("test").worlds[0]))
    manifest = {"format": "cvc.world_manifest/1",
                "worlds": [{"id": wid, "spec": spec,
                            "payload": {"pairs": [[-30, -30, 20, 10], [10, 40, -40, -20]]}}]}  # fmt: skip
    store = tmp_path / "sealed"
    digest = pycvc.sealed_store_seal(str(store), json.dumps(manifest))
    out = tmp_path / "sealed.json"
    argv = ["--cases", "worlds", "--sealed", digest, "--sealed-store", str(store), "--campaign",
            "toy", "--arm", f"trained={trained / 'coef_sdf.pt'}", "--arm", "constant=const:bias",
            "--drive-ticks", "40", "--reach-m", "5", "--boot", "100", "--out", str(out)]  # fmt: skip
    assert arms_eval.main(argv) == 0
    res = json.loads(out.read_text())["results"][0]
    assert res["worlds"][W.short(wid)]["from"] == "manifest" and len(res["seeds"]) == 2
    with pytest.raises(Exception, match="(?i)campaign|again|opened"):
        arms_eval.main(argv)  # a campaign opens it once
    assert [e["outcome"] for e in pycvc.sealed_store_log(str(store))] == ["opened", "refused"]


@needs_worlds
def test_a_data_world_is_scored_by_its_bundle_hash(trained, tmp_path):
    """Austin's place: a city bundle on this machine, named by its content hash, scored beside
    the generated worlds and never trained on."""
    import grl_snam.sdf_nav as sdf_nav
    from grl_snam.tools import arms_eval

    bundle = tmp_path / "city"
    bundle.mkdir()
    occ = np.zeros((101, 101), bool)
    occ[40:60, 40:60] = True
    bounds = (-200.0, -200.0, 200.0, 200.0)
    phi, nx, ny = sdf_nav.build_sdf(occ, bounds, 1.0 / 300.0)  # the npz's own frame, as Austin's
    np.savez(bundle / "nav_sdf.npz", phi=phi, normal_x=nx, normal_y=ny,
             bounds=np.array(bounds, np.float32), center=np.zeros(2, np.float32),
             scale=np.float32(1 / 300.0), region=np.float32(150.0))  # fmt: skip
    (bundle / "terrain.json").write_text("{}")
    w = W.data_world(bundle)
    assert w.kind == "data" and w.id == W.bundle_hash(bundle) and len(w.id) == 64
    out = tmp_path / "data.json"
    assert arms_eval.main(["--cases", "worlds", "--data-world", str(bundle),
                           "--arm", f"trained={trained / 'coef_sdf.pt'}", "--arm", "constant=const:bias",
                           "--pairs-per-world", "3", "--drive-ticks", "30", "--pair-m", "40,80",
                           "--reach-m", "5", "--boot", "100", "--out", str(out)]) == 0  # fmt: skip
    rec = json.loads(out.read_text())["results"][0]["worlds"][w.short]
    assert rec["kind"] == "data" and rec["id"] == w.id and rec["family"] == ""


def test_the_bundle_hash_is_libcvc_s(tmp_path):
    """city_bundle_hash: every file but world.json and export/, in name order, as its name, a NUL,
    its SHA-256 (hex) and a newline; the SHA-256 of that."""
    import hashlib

    (tmp_path / "export").mkdir()
    (tmp_path / "b.bin").write_bytes(b"bee")
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "world.json").write_text('{"hash": "x"}')
    (tmp_path / "export" / "terrain.glb").write_bytes(b"skip")
    want = b"".join(n.encode() + b"\0" + hashlib.sha256(b).hexdigest().encode() + b"\n"
                    for n, b in (("a.json", b"{}"), ("b.bin", b"bee")))  # fmt: skip
    assert W.bundle_hash(tmp_path) == hashlib.sha256(want).hexdigest()


# --------------------------------------------------------------------------- the bootstrap


def test_the_nested_bootstrap_with_one_world_is_the_plain_one():
    xs = [float(v) for v in np.random.default_rng(4).normal(size=40)]
    assert stats.nested_bootstrap_ci(xs, ["w"] * 40, 500, 7) == stats.bootstrap_ci(xs, 500, 7)
    plain = stats.summarize(xs, 500, random.Random(3))
    assert stats.summarize(xs, 500, random.Random(3), groups=["w"] * 40) == plain
    ref = {f"w:{k}": 0.0 for k in range(40)}
    arm = {f"w:{k}": x for k, x in enumerate(xs)}
    assert stats.paired_diff(ref, arm, 500, 5, group=arms_mod.unit_world) == stats.paired_diff(
        ref, arm, 500, 5
    )
    runs_r = [ref, {u: 0.1 for u in ref}]
    runs_a = [arm, {u: x + 0.2 for u, x in arm.items()}]
    assert arms_mod.runs_paired_diff(runs_r, runs_a, 500, 9, group=arms_mod.unit_world) == (
        arms_mod.runs_paired_diff(runs_r, runs_a, 500, 9)
    )


def test_the_nested_bootstrap_resamples_worlds():
    """Pairs that agree within their world and differ between worlds: over pairs alone the
    interval is as narrow as if the 400 pairs were independent; by world it is as wide as 4
    worlds allow."""
    rng = np.random.default_rng(1)
    levels = [-1.0, -0.2, 0.4, 1.2]
    xs = [lv + 0.01 * float(rng.normal()) for lv in levels for _ in range(100)]
    groups = [g for g in "abcd" for _ in range(100)]
    lo, hi = stats.bootstrap_ci(xs, 1000, 2)
    nlo, nhi = stats.nested_bootstrap_ci(xs, groups, 1000, 2)
    assert (nhi - nlo) > 5 * (hi - lo)
    assert nlo <= stats.mean(xs) <= nhi


def test_an_arms_table_on_worlds_nests_its_intervals():
    vals = {"worlds": {"reach": {
        "trained": {f"{w}:{k}": float(w == "a") for w in "abc" for k in range(20)},
        "constant": {f"{w}:{k}": 0.0 for w in "abc" for k in range(20)}}}}  # fmt: skip
    recs = {w: {"id": w * 64, "family": "f", "kind": "generated"} for w in "abc"}
    nested = arms_mod.arms_table(vals, ["trained", "constant"], worlds={"worlds": recs}, n_boot=400)
    flat = arms_mod.arms_table(vals, ["trained", "constant"], n_boot=400)
    d_n = nested["results"][0]["metrics"]["reach"]["constant"]["paired_diff"]["ci95"]
    d_f = flat["results"][0]["metrics"]["reach"]["constant"]["paired_diff"]["ci95"]
    assert nested["results"][0]["worlds"] == recs and "worlds" not in flat["results"][0]
    assert (d_n[1] - d_n[0]) > (d_f[1] - d_f[0])


# --------------------------------------------------------------------------- the scrub's check


GEN = {"source": "generated", "id": "ab" * 32, "digest": "cd" * 32,
       "settings": {"seed": "7", "half": "500"}, "stats": {"buildings": "160"},
       "grid": {"shape": [10, 10], "bounds": [0, 0, 9, 9], "blocked": 0.3, "sha256": "1" * 16}}  # fmt: skip


def test_the_world_check_is_a_digest_comparison():
    other_grid = {**GEN, "grid": {**GEN["grid"], "sha256": "2" * 16}}
    diffs, compared, alike = scrub.world_check(GEN, other_grid, changed=3)
    assert diffs == [] and compared == ["source", "digest"]
    assert alike and "the same world" in alike[0]  # another build's rasterization of it
    moved = {**GEN, "digest": "ef" * 32, "stats": {"buildings": "159"}}
    diffs, compared, _ = scrub.world_check(GEN, moved)
    assert "digest" in diffs[0] and "efefefefefef here" in diffs[0]
    assert any("another libcvc" in d or "made another world" in d for d in diffs[1:])  # the fields
    respec = {**moved, "id": "12" * 32, "settings": {"seed": "8", "half": "500"}}
    diffs, _, _ = scrub.world_check(GEN, respec)
    assert diffs[0].startswith("another world: 121212121212 here")
    assert any("settings differ" in d for d in diffs)


def test_a_record_without_a_digest_is_checked_field_by_field():
    old = {k: v for k, v in GEN.items() if k not in ("id", "digest")}
    assert scrub.world_check(old, GEN) == ([], ["source", "settings", "stats", "grid"], [])


def test_the_scrub_window_shows_the_short_id():
    assert scrub.world_id_text(GEN, GEN) == ("world abababababab, digest cdcdcdcdcdcd: the one "
                                             "deployed on")  # fmt: skip
    assert scrub.world_id_text(GEN, {**GEN, "digest": "ef" * 32}).endswith(
        "deployed on cdcdcdcdcdcd"
    )
    assert scrub.world_id_text(GEN, {"source": "data"}) == ""
