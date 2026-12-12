"""Self-supervised training of the SDF navigation coefficients.

Reads a ``nav_sdf.npz`` (from :mod:`grl_snam.tools.sdf`) and trains
``sdf_nav.CoefMLP`` to predict ``(alpha, beta, gamma)`` for the differentiable SDF
surrogate by back-propagating a reach-goal + no-collision objective through the
rollout — no labels. The net is biased toward the known-good navigating regime, so
it starts near-optimal and converges in a few hundred to a few thousand steps. Runs
on CPU (fast — the SDF removes the per-step obstacle search) or CUDA if present.

The objective is ``goal + 3 col + 0.1 reg`` (:func:`grl_snam.tools.sdf_eval.loss_terms`), in a
sim frame of ``metres_per_unit`` metres per unit (docs/learning-validation.md §9):

- ``metres_per_unit`` (default 20, :data:`grl_snam.tools.sdf_eval.SIM_METRES_PER_UNIT`): the
  physics constants (``d_hat``, ``vmax``, the carrot) are numbers in sim units, tuned where one
  unit is 20 m. ``grl-snam sdf`` frames a map at ~10 units across its region, 300 m per unit on
  Austin, where the same numbers are a 270 m/s robot with a 105 m barrier band. The field is
  read in the sim frame (the same geometry in metres); training and held-out pairs are drawn in
  the npz's own frame, as before, and converted, so they are the same places. ``0`` is the npz's
  own frame (the trainer before §9). The checkpoint's ``meta["scale"]`` is the sim frame's and
  ``meta["sdf_scale"]`` the npz's; a consumer reads the npz in ``meta["scale"]``.
- ``objective`` ``task`` (default): the seek drive's carrot rule each step, the goal term the
  share of possible progress toward arrival not made, the collision margin and temperature in
  metres (``col_margin_m``, ``col_temp_m``). ``end-distance``: the objective before §9 (the
  coefficients once, the squared end distance, a 0.02-unit margin).
- ``leg_ticks`` (``task``'s default 1000, the held-out drive's length): each batch row drives one
  leg, start to goal, across optimizer steps, ``horizon`` steps a step from where it stopped,
  and is redrawn when it arrives or after ``leg_ticks`` ticks. The objective's windows then see
  the whole of a 300-600 m leg, stalls behind buildings included, where a fresh draw sees its
  first 30 m. ``0``: fresh pairs every step, from rest (``end-distance`` always).
- ``reg_centre`` (``task`` only; default the net's bias regime ``(1, 3, 4)``): the
  ``(alpha, beta, gamma)`` the ``reg`` term pulls toward. The net still starts at its bias; only
  the pull moves (docs/learning-validation.md §10).
- ``pick`` ``clean-reach`` (default): the held-out pick is the share of held-out pairs reached
  with no penetration tick, a fitness the objective also serves; ``reach`` is the pick before §9.

Two settings decide the gradient, and neither changes a forward value:

- ``bptt_window`` (default 7): the backward is truncated every that many rollout steps. Through
  the full 28-step horizon it is the derivative of a chaotic map. On dense geometry in the
  field's units (Austin: 1 unit = 300 m, so rr is 0.01 units and one SDF cell is 0.0098), an
  agent near a wall bounces among buildings like a dispersing billiard. The barrier's curvature
  and the turn of the wall normal from cell to cell then multiply a perturbation by ~1.65 a
  step, and the gradient grows as ~1.65**window (median norm 7.8e4 at 28 steps, 2.2 at 7). Full
  BPTT clipped every optimizer step, so Adam followed whichever few samples exploded.
- ``col_grad`` (default on): the collision term carries gradient. Without it the rollout's
  clearance is detached, so ``col`` is a constant to the optimizer. A clean gradient then lowers
  ``goal`` by weakening the wall barrier while ``col`` climbs, and the loss rises.

``metres_per_unit=0, objective="end-distance", bptt_window=0, col_grad=False`` is the trainer
before the fix; seed 0 for 200 steps on the CPU reproduces the published ``coef_sdf.pt`` bit for
bit (docs/learning-validation.md §2.2, §8). With ``bptt_window=7, col_grad=True`` and
``pick="reach"`` it is §8's trainer.

The learning instruments (:mod:`grl_snam.learning_history`) are opt-in, as in coef-train:

- ``history``: the per-step loss terms, the gradient norm before the clip and the learning
  rate, and per checkpoint each head's mean and spread on a fixed probe batch and its
  ``||dtheta|| / ||theta||``. ``grad_terms_every`` adds each weighted term's own gradient norm
  every that many steps (``grad_norm.terms.<term>``; extra backward passes, same update).
- ``checkpoint_every``: the policy every N steps as ``<out stem>.stepNNNNNN.pt``, step 0 (the
  untrained net) included.
- ``val_frac``: hold out that fraction of the working region's ``val_blocks x val_blocks``
  blocks (:func:`grl_snam.tools.sdf_eval.block_split`). Training starts are drawn only outside
  them. Each checkpoint scores fixed held-out pairs started inside them: the objective's terms,
  and the seek drive's reach, penetration, path length, clearance and time to goal. The
  checkpoint with the best ``pick`` is kept as ``<out stem>.best_heldout.pt``; a best at step 0
  means no step beat the untrained net on held-out pairs. ``val_ticks`` (default 1000: 60 s, in
  which a 300-600 m Austin leg at 18 m/s has room for a detour) and ``reach_tol`` (in the npz's
  units: 0.05 is 15 m on Austin) set the drive.

With none of them on, training draws and weights are what they were. ``val_frac`` changes the
training pool, so it changes the weights; the instruments alone do not.

**Worlds** (``worlds``, a :class:`WorldsCfg`; ``grl-snam train --worlds SPLIT.json``): in place of
one npz, the generated worlds of a split's role, named by id (:mod:`grl_snam.worlds`,
docs/training-on-generated-worlds.md):

- each step draws one world of the role by the run's seed (a numpy generator of its own: the torch
  draws are the npz path's), or keeps the last for ``world_steps`` steps in a row, and every world
  the steps draw is made before the first;
- each world's SDF is made once from its navigator's grid, in the sim frame (``metres_per_unit``,
  the world's metres unchanged), and kept by its id; a row's leg continues on its own world;
- a pair's goal is ``pair_m`` metres from its start (Austin's legs, 300-600 m), arrival within
  ``reach_m``;
- held-out pairs come from the ``validation_role``'s worlds only (``val_worlds`` of them, drawn
  with ``val_seed``; ``val_pairs`` over them), never from a training world; ``best_heldout``
  picks on them. ``val_frac`` is refused: these runs are held out by world, not by block;
- the history header's ``worlds`` and every checkpoint's ``meta["worlds"]`` record the split id,
  the family id, each role and its world ids (the training role's: those its steps draw), each
  world's family and digest; a step record names its world, a checkpoint record the validation
  worlds' own numbers (``per_world``).
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch

import grl_snam.sdf_nav as sdf_nav

from .. import worlds as worlds_mod
from ..learning_history import CoefTrainMonitor, CoefTrainMonitorCfg, coef_heads
from . import sdf_eval, train_leg

#: ``train_sdf``'s objectives: :data:`sdf_eval.OBJECTIVES`, and ``leg`` (:mod:`.train_leg`).
OBJECTIVES = (*sdf_eval.OBJECTIVES, "leg")


@dataclass
class WorldsCfg:
    """``train_sdf``'s worlds (the module docstring's "Worlds"): a split's ``role`` to train on,
    its ``validation_role`` to pick on (``None``: no held-out pick), and how the worlds are made
    and their pairs drawn."""

    split: str | tuple
    role: str = "train"
    validation_role: str | None = None
    families: tuple = ()
    registry: tuple = ()
    inputs: dict = field(default_factory=dict)
    cache: str | None = None
    keep: int = 32
    cell_m: float = worlds_mod.CELL_M
    pair_m: tuple = worlds_mod.PAIR_M
    reach_m: float = worlds_mod.REACH_M
    val_worlds: int | None = 8
    #: The training pool: the first this many worlds of each split's role (None: all of them).
    train_worlds: int | None = None
    #: Each drawn world is trained on for this many consecutive steps (1: a world a step). With
    #: ``leg_ticks``, about ``leg_ticks / horizon`` lets each row drive a whole leg on it.
    world_steps: int = 1
    #: Worlds a step draws, without replacement (the leg objective's ``EsCfg.worlds``; 1 for the
    #: task objective).
    step_worlds: int = 1


class _Task:
    """One scene the trainer drives on: its field (the sim frame), its start pool (sim units),
    how far a goal is drawn (``dd(n, device)``, sim units), the reach tolerance (sim units) and
    its legs (``leg_ticks``: each batch row's leg, kept across the steps on this scene)."""

    def __init__(self, field, poolt, dd, tol, name=None):
        self.field, self.poolt, self.dd, self.tol, self.name = field, poolt, dd, tol, name
        self.legs = None

    def draw(self, n):
        dev = self.poolt.device
        si = torch.randint(0, len(self.poolt), (n,), device=dev)
        o0 = self.poolt[si]
        ang = torch.rand(n, device=dev) * 6.2832
        dd = self.dd(n, dev)
        return o0, o0 + torch.stack([torch.cos(ang), torch.sin(ang)], -1) * dd.unsqueeze(-1)


def train_sdf(
    sdf_npz: str | None,
    out: str = "coef_sdf.pt",
    *,
    steps: int = 1500,
    batch: int = 128,
    horizon: int = 28,
    dt: float = 0.06,
    d_hat: float = 0.35,
    robot_radius_world: float = 3.0,
    vmax: float = 0.9,
    nsub_infer: int = 3,
    lr: float = 3e-4,
    threads: int = 6,
    seed: int = 0,
    log_every: int = 300,
    device: str | None = None,
    history: str | None = None,
    checkpoint_every: int = 0,
    val_frac: float = 0.0,
    val_seed: int = 0,
    val_blocks: int = 8,
    val_pairs: int = 256,
    val_ticks: int = 1000,
    reach_tol: float = 0.05,
    bptt_window: int = 7,
    col_grad: bool = True,
    grad_terms_every: int = 0,
    metres_per_unit: float = sdf_eval.SIM_METRES_PER_UNIT,
    objective: str = "task",
    col_margin_m: float = 0.4,
    col_temp_m: float = 0.4,
    pick: str = "clean-reach",
    leg_ticks: int | None = None,
    reg_centre: tuple[float, float, float] | None = None,
    worlds: WorldsCfg | None = None,
    state_inputs: bool = False,
    init_bias: tuple[float, float, float] | None = None,
    es: train_leg.EsCfg | None = None,
) -> str:
    """Train the SDF coefficient net on ``sdf_npz``, or on a split's worlds (``worlds``, with
    ``sdf_npz`` None), and save a checkpoint ``.pt`` (state dict + physics ``meta``) plus a
    ``_result.json``. Returns the checkpoint path. ``device`` ``None`` picks CUDA when present;
    the instruments and the worlds are in the module docstring."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r} ({', '.join(OBJECTIVES)})")
    if pick not in PICKS:
        raise ValueError(f"unknown pick {pick!r} ({', '.join(PICKS)})")
    if (sdf_npz is None) == (worlds is None):
        raise ValueError("train on an sdf_npz or on worlds, one of them")
    leg = objective == "leg"
    if leg:
        if worlds is None:
            raise ValueError("the leg objective trains on worlds")
        es = es or train_leg.EsCfg()
        worlds.step_worlds = int(es.worlds)
    elif es is not None:
        raise ValueError("es is the leg objective's")
    if leg_ticks is None:
        leg_ticks = 1000 if objective in ("task", "leg") else 0
    if leg_ticks > 0 and objective not in ("task", "leg"):
        raise ValueError("leg_ticks is the task objective's (and the leg objective's)")
    if reg_centre is not None and objective not in ("task", "leg"):
        raise ValueError("reg_centre is the task objective's (and the leg objective's)")
    held_blocks, held_pool = None, None
    if worlds is None:
        d = np.load(sdf_npz)
        phi, nxg, nyg = d["phi"], d["normal_x"], d["normal_y"]
        bounds = [float(v) for v in d["bounds"]]
        center = [float(v) for v in d["center"]]
        npz_scale = float(d["scale"])
        region = float(d["region"])
        # The task (pools, pairs, legs, reach_tol) is drawn in the npz's frame; the sim runs in
        # `scale`'s. k converts: k == 1.0 (metres_per_unit 0) multiplies nothing.
        scale = sdf_eval.sim_scale(npz_scale, metres_per_unit)
        k = scale / npz_scale
        rr_task = robot_radius_world * npz_scale
        rr = robot_radius_world * scale
        task_field = sdf_nav.SDFField(phi, nxg, nyg, bounds, center, npz_scale, device=dev)
        task_scene = sdf_eval.SdfScene(task_field, phi, bounds, center, npz_scale, region)
        scene = sdf_eval.in_frame(task_scene, scale)
        field = scene.field
        mnx, mny, mxx, mxy = bounds
        lo_phi, hi_phi = scene.phi.min(), scene.phi.max()
        print(
            "device=%s field=%s phi[%.2f,%.2f] rr=%.3f S=%.5f (%.1f m/unit; npz %.1f m/unit)"
            % (dev, phi.shape, lo_phi, hi_phi, rr, scale, 1 / scale, 1 / npz_scale)
        )

        # drivable free-point pool (normalized, centered) within the working region
        ny_, nx_ = phi.shape
        gxs = np.linspace(mnx, mxx, nx_)
        gys = np.linspace(mny, mxy, ny_)
        grid_x, grid_y = np.meshgrid(gxs, gys)
        free = phi > (rr_task + 0.02)
        reg = (np.abs(grid_x - center[0]) < region) & (np.abs(grid_y - center[1]) < region)
        sel = free & reg
        pool = np.stack(
            [(grid_x[sel] - center[0]) * npz_scale, (grid_y[sel] - center[1]) * npz_scale], 1
        )
        pool = pool.astype(np.float32)
        if val_frac > 0.0:
            held_blocks = sdf_eval.block_split(val_blocks, val_frac, val_seed)
            pool, held_pool = sdf_eval.split_pool(pool, region * npz_scale, val_blocks, held_blocks)
            print(
                "held out %d of %d blocks: %d points"
                % (len(held_blocks), val_blocks**2, len(held_pool))
            )
        poolt = torch.from_numpy(pool).to(dev)
        if k != 1.0:
            poolt = poolt * k
        print("pool=%d drivable points" % len(pool))

        def dd_npz(n, dev):
            dd = 1.0 + torch.rand(n, device=dev)  # 1..2 local goal (npz units)
            return dd * k if k != 1.0 else dd

        tasks = _OneTask(_Task(field, poolt, dd_npz, reach_tol * k))
        reach_tol_m = round(reach_tol / npz_scale, 6)
        frame = dict(bounds=bounds, sdf_npz=os.path.abspath(sdf_npz), sdf_scale=npz_scale)
    else:
        if metres_per_unit <= 0:
            raise ValueError("worlds are made in the sim frame: metres_per_unit > 0")
        if val_frac > 0.0:
            raise ValueError("worlds are held out by world (a validation role), not by block")
        scale = 1.0 / float(metres_per_unit)
        rr = robot_radius_world * scale
        tasks = _WorldTasks(
            worlds, steps=steps, seed=seed, val_seed=val_seed, scale=scale, rr=rr, device=dev
        )
        first = tasks.scene(0)
        center, region = first.scene.center, first.scene.region
        reach_tol_m = float(worlds.reach_m)
        frame = dict(bounds=first.scene.bounds, sdf_npz=None, sdf_scale=scale)

    coef = dict(in_dim=5 + (len(sdf_nav.STATE_FEATS) if state_inputs else 0),
                use_state=bool(state_inputs))  # fmt: skip
    if init_bias is not None:
        coef["bias"] = tuple(float(x) for x in init_bias)
    if state_inputs and objective not in ("task", "leg"):
        raise ValueError("a state net trains on the task or leg objective")
    model = sdf_nav.CoefMLP(**coef).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    kw = dict(rr=rr, d_hat=d_hat, dt=dt, vmax=vmax)
    obj = dict(kind=objective, window=bptt_window, col_grad=col_grad)
    if objective == "task":
        obj.update(
            carrot_m=36.0, col_margin_m=col_margin_m, col_temp_m=col_temp_m,
            reach_tol_m=reach_tol_m,
        )  # fmt: skip
        if reg_centre is not None:  # absent: the bias regime (1, 3, 4), as before
            obj["reg_centre"] = [float(x) for x in reg_centre]
    elif leg:
        obj = dict(kind="leg", ticks=leg_ticks, nsub=nsub_infer, carrot_m=36.0,
                   reach_tol_m=reach_tol_m, leg_floor=train_leg.LEG_FLOOR,
                   reg_weight=train_leg.REG_WEIGHT,
                   reg_centre=[float(x) for x in (reg_centre or (1.0, 3.0, 4.0))],
                   es=dict(vars(es)))  # fmt: skip
    meta = {
        "scale": scale,
        "center": center,
        "region": region,
        "rr": rr,
        "d_hat": d_hat,
        "dt": dt,
        "horizon": horizon,
        "nsub": nsub_infer,
        "vmax": vmax,
        "steps": steps,
        "bounds": frame["bounds"],
        "kind": "sdf",
        "sdf_npz": frame["sdf_npz"],
        "sdf_scale": frame["sdf_scale"],
        "metres_per_unit": 1.0 / scale,
        "objective": obj,
        "pick": pick,
        "leg_ticks": leg_ticks,
    }
    if state_inputs or init_bias is not None:  # absent: the 5-input net at the (1, 3, 4) bias
        meta["coef"] = {"in_dim": coef["in_dim"], "use_state": coef["use_state"],
                        "bias": [float(x) for x in model.bias.tolist()]}  # fmt: skip
        if state_inputs:
            meta["coef"]["state_feats"] = list(sdf_nav.STATE_FEATS)
    o = dict(history=history, checkpoint_every=checkpoint_every, seed=seed, lr=lr,
             val_pairs=val_pairs, val_ticks=val_ticks, nsub=nsub_infer, objective=obj, pick=pick)  # fmt: skip
    monitor = None
    if worlds is not None:
        meta["worlds"] = tasks.record()
        if history or checkpoint_every > 0 or worlds.validation_role:
            monitor, probe = _world_monitor(out, meta, tasks, kw, val_seed=val_seed, **o)
            monitor.begin(model, probe)
    elif history or checkpoint_every > 0 or val_frac > 0.0:
        monitor, probe = _monitor(
            out, meta, scene, task_scene, pool, held_pool, held_blocks, kw, val_frac=val_frac,
            val_seed=val_seed, val_blocks=val_blocks, reach_tol=reach_tol, rr_task=rr_task, **o,
        )  # fmt: skip
        monitor.begin(model, probe)

    t0 = time.time()
    if leg:
        train_leg.train_es(
            model, tasks, monitor, steps=steps, seed=seed, lr=lr, es=es,
            drive=train_leg.drive_for_leg(kw, ticks=leg_ticks, nsub=nsub_infer,
                                          reach_m=reach_tol_m, scale=scale),
            reg_centre=obj["reg_centre"], reach_m=reach_tol_m, scale=scale,
            log_every=max(1, log_every // 12),
        )  # fmt: skip
    for it in range(0 if leg else steps):
        task = tasks.task(it)
        field = task.field
        if leg_ticks > 0 and task.legs is None:  # each row drives one leg across steps
            o_l, g_l = task.draw(batch)
            v_l, age = torch.zeros_like(o_l), torch.zeros(batch, device=dev)
            task.legs = dict(o=o_l, g=g_l, v=v_l, age=age)
            if model.use_state:
                task.legs["ds"] = sdf_nav.DriveState(o_l, g_l, vmax=vmax, dt=dt)
        legs = task.legs
        state = None
        if legs is None:
            o0, goal = task.draw(batch)
            lk = {}
        else:
            o0, goal, state = legs["o"], legs["g"], {}
            lk = dict(v0=legs["v"], state=state, drive_state=legs.get("ds"))
        t, (al, be, ga) = sdf_eval.loss_terms(
            model, field, o0, goal, horizon=horizon, **kw, **obj, **lk
        )
        loss, loss_goal, loss_col, loss_reg = t["loss"], t["goal"], t["col"], t["reg"]
        term_grads = None
        if monitor is not None and grad_terms_every > 0 and it % grad_terms_every == 0:
            term_grads = _term_grad_norms(model, t)
        opt.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if legs is not None:
            legs.update(o=state["o"], v=state["v"], age=legs["age"] + horizon)
            done = ((legs["g"] - legs["o"]).norm(dim=-1) < task.tol) | (legs["age"] >= leg_ticks)
            nd = int(done.sum())
            if nd:
                o_n, g_n = task.draw(nd)
                legs["o"][done], legs["g"][done] = o_n, g_n
                legs["v"][done] = 0.0
                legs["age"][done] = 0.0
                if "ds" in legs:
                    legs["ds"].start(legs["o"], legs["g"], done)
        if monitor is not None:
            terms = {"loss": loss.item(), "goal": loss_goal.item(), "col": loss_col.item()}
            terms["reg"] = loss_reg.item()
            monitor.window(terms, grad_norm, opt.param_groups[0]["lr"], 5.0, term_grads)
            monitor.end_step(it, model, None if task.name is None else {"world": task.name})
        if it % log_every == 0:
            print(
                "it=%d/%d L_goal=%.3f L_col=%.3f al=%.2f be=%.2f ga=%.2f (%.0fs)%s"
                % (
                    it,
                    steps,
                    float(loss_goal),
                    float(loss_col),
                    float(al.mean()),
                    float(be.mean()),
                    float(ga.mean()),
                    time.time() - t0,
                    "" if task.name is None else f" world {task.name}",
                ),
                flush=True,
            )
    if monitor is not None:
        monitor.finish(steps, model)
        if monitor.best_step is not None:
            print("best held-out %s %.4f at step %d" % (pick, monitor.best, monitor.best_step))
    dt_total = time.time() - t0
    print(
        "TIME %d steps %.1fs = %.1f ms/step on %s"
        % (steps, dt_total, 1000 * dt_total / max(1, steps), dev)
    )

    torch.save({"model_state_dict": model.state_dict(), "meta": meta}, out)
    print("SAVED %s" % out)
    with open(os.path.splitext(out)[0] + "_result.json", "w") as fh:
        json.dump(
            {"steps": steps, "ms_per_step": 1000 * dt_total / max(1, steps), "device": str(dev)}, fh
        )
    return out


class _OneTask:
    """The npz's one scene, every step."""

    def __init__(self, task: _Task):
        self._task = task

    def task(self, it: int) -> _Task:
        return self._task


class _WorldTasks:
    """The worlds of a split's training role (``cfg.role``), one drawn per step by the run's seed
    (a numpy generator of its own, so the torch draws are the npz path's), each world's scene made
    once and kept by its id (:class:`grl_snam.worlds.WorldScenes`), and the validation role's
    worlds and their fixed pairs. Its :meth:`record` is what the history header and every
    checkpoint keep."""

    def __init__(self, cfg: WorldsCfg, *, steps, seed, val_seed, scale, rr, device, log=print):
        self.cfg = cfg
        self.scale, self.rr, self.seed = scale, rr, int(seed)
        self.split = worlds_mod.read_splits(cfg.split, families=cfg.families,
                                            registry=cfg.registry)  # fmt: skip
        parts = getattr(self.split, "splits", [self.split])
        first = cfg.train_worlds
        if first is not None and first < 1:
            raise ValueError("train_worlds: at least 1")
        if len(parts) > 1:
            self.train = self.split.role(cfg.role, first=first)
        else:
            self.train = self.split.role(cfg.role)
            if first is not None:
                self.train.worlds = self.train.worlds[: int(first)]
        if not self.train.worlds:
            raise ValueError(f"role {cfg.role!r} has no worlds")
        bad = [w for w in self.train.worlds if w.kind != "generated"]
        if bad:
            raise ValueError(f"world {bad[0].short} is a data world: it is never trained on")
        self.validation = None
        if cfg.validation_role:
            if cfg.validation_role == cfg.role:
                raise ValueError("the validation role is the training role")
            self.validation = self.split.role(cfg.validation_role)
            shared = set(self.train.ids) & set(self.validation.ids)
            if shared:
                raise ValueError(f"world {worlds_mod.short(min(shared))} is in both roles")
            self._val_parts = [p.role(cfg.validation_role) for p in parts]
        self.scenes = worlds_mod.WorldScenes(
            self.split, cell_m=cfg.cell_m, metres_per_unit=1.0 / scale, rr=rr, inputs=cfg.inputs,
            cache=cfg.cache, keep=cfg.keep, device=device, log=log,
        )  # fmt: skip
        gen = np.random.default_rng([int(seed), 0x574F524C44])  # "WORLD"
        k = int(cfg.world_steps)
        if k < 1:
            raise ValueError("world_steps: at least 1")
        kw = int(cfg.step_worlds)
        if kw < 1 or kw > len(self.train.worlds):
            raise ValueError(f"step_worlds: 1 to the pool's {len(self.train.worlds)}")
        if kw > 1:  # each step its own worlds, distinct within the step
            if k != 1:
                raise ValueError("world_steps with step_worlds: one of them")
            n = len(self.train.worlds)
            self.order = np.stack([gen.choice(n, size=kw, replace=False)
                                   for _ in range(max(1, steps))])  # fmt: skip
        elif k == 1:
            self.order = gen.integers(0, len(self.train.worlds), size=max(1, steps))
        else:  # a world drawn for k steps in a row
            draws = gen.integers(0, len(self.train.worlds), size=max(1, -(-steps // k)))
            self.order = np.repeat(draws, k)[: max(1, steps)]
        drawn = list(dict.fromkeys(int(i) for i in self.order.reshape(-1)))
        self.drawn = [self.train.worlds[i] for i in drawn]
        if len(self.drawn) > cfg.keep and not cfg.cache:
            log(f"{len(self.drawn)} worlds to train on, {cfg.keep} kept in memory and no cache: "
                "a world drawn again is made again (--world-cache)")  # fmt: skip
        self.digests: dict[str, str] = {}
        for w in self.drawn:  # every world made (and its digest known) before the first step
            self.digests[w.id] = self.scenes(w).digest
        self.val_worlds = []
        if self.validation is not None:  # with several splits, val_worlds of each
            for p in self._val_parts:
                self.val_worlds += worlds_mod.sample_worlds(p.worlds, cfg.val_worlds, val_seed)
            for w in self.val_worlds:
                self.digests[w.id] = self.scenes(w).digest
        self._tasks: OrderedDict[str, _Task] = OrderedDict()
        lo, hi = (float(m) * scale for m in cfg.pair_m)

        def dd(n, dev):
            return lo + torch.rand(n, device=dev) * (hi - lo)

        self._dd = dd
        log(f"training on {len(self.drawn)} of the {len(self.train.worlds)} worlds of role "
            f"{cfg.role!r} (split {worlds_mod.short(self.split.id)}"
            f"{'' if first is None else f', the first {first} of each split'}); validation: "
            f"{len(self.val_worlds)} worlds")  # fmt: skip

    def scene(self, it: int):
        i = self.order[it % len(self.order)]
        return self.scenes(self.train.worlds[int(i if np.ndim(i) == 0 else i[0])])

    def generation(self, it: int, worlds: int, legs: int):
        """Step ``it``'s worlds (``cfg.step_worlds`` of them) and ``legs`` pairs on each, drawn
        as held-out pairs are (``worlds.world_pairs``: start and goal free, ``pair_m`` apart) with
        a seed of the run's and the step's: ``(scenes, starts, goals, names)``, the pairs
        ``[worlds, legs, 2]`` in the sim frame."""
        row = np.atleast_1d(self.order[it])
        if len(row) != worlds:
            raise ValueError(f"step {it} drew {len(row)} worlds, not {worlds}")
        seed = (self.seed + 1) * 1_000_000 + int(it)
        scenes, st, gl = [], [], []
        for i in row:
            ws = self.scenes(self.train.worlds[int(i)])
            s, g = worlds_mod.world_pairs(ws, legs, seed, rr=self.rr, pair_m=self.cfg.pair_m)
            scenes.append(ws)
            st.append(s)
            gl.append(g)
        return scenes, torch.stack(st), torch.stack(gl), [ws.world.short for ws in scenes]

    def task(self, it: int) -> _Task:
        w = self.train.worlds[int(self.order[it])]
        t = self._tasks.get(w.id)
        if t is None:
            ws = self.scenes(w)
            poolt = torch.from_numpy(ws.pool).to(ws.scene.field.dev)
            t = _Task(ws.scene.field, poolt, self._dd, self.cfg.reach_m * self.scale, w.short)
            self._tasks[w.id] = t
            while len(self._tasks) > self.cfg.keep:  # its legs go with it
                self._tasks.popitem(last=False)
        else:
            self._tasks.move_to_end(w.id)
        return t

    def record(self) -> dict:
        """The family id, the split id and each role's id and world ids (the training role's: the
        worlds its steps draw), each world's digest, and how the worlds were made and paired."""
        rec = {"split": self.split.id, "family": self.split.family_id,
               "train": self.train.record([w.id for w in self.drawn]),
               "validation": None if self.validation is None
               else self.validation.record([w.id for w in self.val_worlds]),
               "families": {w.id: w.family for w in self.drawn + self.val_worlds},
               "digests": dict(self.digests), "cell_m": self.cfg.cell_m,
               "pair_m": list(self.cfg.pair_m), "reach_m": self.cfg.reach_m,
               "edge_m": worlds_mod.EDGE_M}  # fmt: skip
        if self.cfg.train_worlds is not None:
            rec["train"]["pool"] = len(self.train.worlds)
            rec["train_worlds"] = int(self.cfg.train_worlds)
        if self.cfg.world_steps != 1:
            rec["world_steps"] = int(self.cfg.world_steps)
        if self.cfg.step_worlds != 1:
            rec["step_worlds"] = int(self.cfg.step_worlds)
        return rec


def _term_grad_norms(model, terms: dict) -> dict[str, float]:
    """Each weighted loss term's gradient norm (``goal``, ``3 col``, ``0.1 reg``), before any
    clip. Extra backward passes that leave ``.grad`` and the update untouched."""
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for name, w in (("goal", 1.0), ("col", 3.0), ("reg", 0.1)):
        term = terms[name]
        if not term.requires_grad:
            out[name] = 0.0
            continue
        gs = torch.autograd.grad(w * term, params, retain_graph=True, allow_unused=True)
        sq = sum(float((g.double() ** 2).sum()) for g in gs if g is not None)
        out[name] = sq**0.5
    return out


#: The held-out pick (``train_sdf``'s ``pick``): the history field it maximizes, and its name.
PICKS = {
    "clean-reach": ("clean_reach", "heldout seek-drive reach without penetration"),
    "reach": ("reach", "heldout seek-drive reach"),
}


def _stem(out: str) -> str:
    return out[: -len(".pt")] if out.endswith(".pt") else out


def _monitor(out, meta, scene, task_scene, pool, held_pool, held_blocks, kw, **o):
    """The instruments for :func:`train_sdf` (see the module docstring): the monitor, and the
    probe that reads the heads on its fixed batch (pairs from the training pool). ``pool`` and
    ``held_pool`` are in ``task_scene``'s frame (the npz's); pairs are drawn there and converted
    to ``scene``'s."""
    k = scene.scale / task_scene.scale

    def pairs(p, n, seed):
        s, g = sdf_eval.sample_pairs(task_scene, p, n, seed, rr=o["rr_task"])
        return (s * k, g * k) if k != 1.0 else (s, g)

    stem = _stem(out)
    every = o["checkpoint_every"]

    def save(model, path):
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"model_state_dict": state, "meta": meta}, path)

    fitness = None
    hdr = {"trainer": "grl-snam train", "seed": o["seed"], "lr": o["lr"], "steps": meta["steps"]}
    hdr["objective"] = o["objective"]
    hdr.update(
        metres_per_unit=meta["metres_per_unit"], sdf_scale=meta["sdf_scale"],
        leg_ticks=meta["leg_ticks"],
    )  # fmt: skip
    if held_pool is not None:
        hs, hg = pairs(held_pool, o["val_pairs"], o["val_seed"])
        drive = dict(kw, nsub=o["nsub"], ticks=o["val_ticks"], reach_tol=o["reach_tol"] * k)
        field_key, fitness_name = PICKS[o["pick"]]

        def fitness(model):
            terms = sdf_eval.objective_terms(
                model, scene, hs, hg, horizon=meta["horizon"], **kw, **o["objective"]
            )
            d = sdf_eval.seek_drive(model, scene, hs, hg, **drive)
            got = {f"obj_{k}": v for k, v in terms.items()}
            got.update(sdf_eval.drive_summary(d, kw["dt"]))
            got["fitness"] = got[field_key]
            return got

        hdr.update(
            val_frac=o["val_frac"], val_seed=o["val_seed"], val_blocks=o["val_blocks"],
            heldout_blocks=held_blocks, heldout_pairs=o["val_pairs"], heldout_ticks=o["val_ticks"],
            reach_tol=o["reach_tol"], fitness=fitness_name, pick=o["pick"],
        )  # fmt: skip
    cfg = CoefTrainMonitorCfg(
        history=o["history"] or None,
        checkpoint_every=every,
        checkpoint_prefix=stem if every > 0 else None,
        checkpoint_ext=".pt",
        best_path=f"{stem}.best_heldout.pt" if held_pool is not None else None,
    )
    monitor = CoefTrainMonitor(cfg, save=save, fitness=fitness, meta=hdr)
    po, pg = pairs(pool, cfg.probe_agents, cfg.probe_seed)
    if o["objective"]["kind"] == "task":  # the heads where the net is used: at the seek carrot
        pg = sdf_eval.carrot_of(po, pg, o["objective"]["carrot_m"] * scene.scale)
    return monitor, lambda m: coef_heads(m, _probe_feats(m, scene.field, po, pg))


def _world_monitor(out, meta, tasks: _WorldTasks, kw, **o):
    """The instruments for :func:`train_sdf` on worlds: the monitor, and the probe that reads the
    heads on its fixed batch (pairs on the first world the steps draw). With a validation role,
    each checkpoint scores fixed pairs on its worlds (``val_pairs`` over them, drawn per world
    from ``val_seed`` and the world's id): the objective's terms and the seek drive over every
    pair, the pick's fitness on them, and each world's own (``per_world``)."""
    stem = _stem(out)
    every = o["checkpoint_every"]
    cfg = tasks.cfg

    def save(model, path):
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"model_state_dict": state, "meta": meta}, path)

    fitness = None
    hdr = {"trainer": "grl-snam train", "seed": o["seed"], "lr": o["lr"], "steps": meta["steps"]}
    hdr["objective"] = o["objective"]
    hdr.update(
        metres_per_unit=meta["metres_per_unit"], sdf_scale=meta["sdf_scale"],
        leg_ticks=meta["leg_ticks"], worlds=meta["worlds"],
    )  # fmt: skip
    pair = dict(rr=kw["rr"], pair_m=cfg.pair_m)
    val = []
    if tasks.val_worlds:
        counts = worlds_mod.split_pairs(o["val_pairs"], len(tasks.val_worlds))
        for w, n in zip(tasks.val_worlds, counts, strict=True):
            ws = tasks.scenes(w)
            val.append((ws, *worlds_mod.world_pairs(ws, n, o["val_seed"], **pair)))
        drive = dict(kw, nsub=o["nsub"], ticks=o["val_ticks"], reach_tol=cfg.reach_m * tasks.scale)
        field_key, fitness_name = PICKS[o["pick"]]
        # Every validation world's pairs in one drive: each world's rows sample its own field
        # (sdf_nav.StackedSDFField) and go through the net in a call of their own
        # (sdf_nav.RowBlocks), so each pair drives as on its world alone, bit for bit.
        sc0 = val[0][0].scene
        stacked = sdf_eval.SdfScene(
            sdf_nav.StackedSDFField([v[0].scene.field for v in val], [len(v[1]) for v in val]),
            None, sc0.bounds, sc0.center, sc0.scale, sc0.region,
        )  # fmt: skip
        all_s = torch.cat([v[1] for v in val])
        all_g = torch.cat([v[2] for v in val])
        cuts = stacked.field.offsets

        leg = o["objective"]["kind"] == "leg"
        # The leg objective's held-out terms come from the pick's own drive; beside them, the
        # task objective's (§9) at the same centre, for reference (``task_*``).
        task_obj = o["objective"]
        if leg:
            task_obj = dict(kind="task", carrot_m=task_obj["carrot_m"], col_margin_m=0.4,
                            col_temp_m=0.4, reach_tol_m=task_obj["reach_tol_m"],
                            reg_centre=task_obj["reg_centre"])  # fmt: skip

        def fitness(model):
            sums, n_all, per = {}, 0, {}
            for ws, hs, hg in val:
                terms = sdf_eval.objective_terms(
                    model, ws.scene, hs, hg, horizon=meta["horizon"], **kw, **task_obj
                )
                n = len(hs)
                for k, v in terms.items():
                    sums[k] = sums.get(k, 0.0) + v * n
                n_all += n
            blocks = sdf_nav.RowBlocks([model] * len(val), [len(v[1]) for v in val])
            # The leg objective's pick drives on its trainer's device, a tick a CUDA graph there.
            dkw = dict(reg_centre=o["objective"]["reg_centre"], graph=True) if leg else {}
            pooled = sdf_eval.seek_drive(blocks, stacked, all_s, all_g, **drive, **dkw)
            for (ws, hs, _), a, b in zip(val, cuts, cuts[1:], strict=False):
                d = {k: v[a:b] for k, v in pooled.items()}
                s = sdf_eval.drive_summary(d, kw["dt"])
                per[ws.world.short] = {
                    "fitness": s[field_key],
                    "reach": s["reach"],
                    "pairs": len(hs),
                }
            got = {f"{'task' if leg else 'obj'}_{k}": v / n_all for k, v in sums.items()}
            if leg:
                lt = train_leg.leg_terms(pooled, all_s, all_g, scale=tasks.scale,
                                         reach_m=cfg.reach_m)  # fmt: skip
                got.update({f"obj_{k}": float(lt[k].mean()) for k in ("loss", "leg", "reg")})
            got.update(sdf_eval.drive_summary(pooled, kw["dt"]))
            got["fitness"] = got[field_key]
            got["per_world"] = per
            return got

        hdr.update(
            val_seed=o["val_seed"], heldout_pairs=sum(counts), heldout_ticks=o["val_ticks"],
            reach_m=cfg.reach_m, fitness=fitness_name, pick=o["pick"],
        )  # fmt: skip
    mcfg = CoefTrainMonitorCfg(
        history=o["history"] or None,
        checkpoint_every=every,
        checkpoint_prefix=stem if every > 0 else None,
        checkpoint_ext=".pt",
        best_path=f"{stem}.best_heldout.pt" if val else None,
    )
    monitor = CoefTrainMonitor(mcfg, save=save, fitness=fitness, meta=hdr)
    ws0 = tasks.scene(0)
    po, pg = worlds_mod.world_pairs(ws0, mcfg.probe_agents, mcfg.probe_seed, **pair)
    if o["objective"]["kind"] in ("task", "leg"):  # the heads where the net is used: the carrot
        pg = sdf_eval.carrot_of(po, pg, o["objective"]["carrot_m"] * tasks.scale)
    return monitor, lambda m: coef_heads(m, _probe_feats(m, ws0.scene.field, po, pg))


def _probe_feats(model, field, po, pg):
    """The probe batch's features: a state net's (:data:`sdf_nav.STATE_FEATS`) are a leg's first
    tick, at rest (progress 1, speed 0, rate 0, elapsed 0)."""
    if not sdf_nav.wants_state(model):
        return sdf_nav.coef_feats(field, po, pg)
    st = torch.zeros(po.shape[0], len(sdf_nav.STATE_FEATS), device=po.device)
    st[:, 0] = 1.0
    return sdf_nav.coef_feats(field, po, pg, state=st)
