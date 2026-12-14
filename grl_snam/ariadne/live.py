"""GRL-SNAM's live demos (:mod:`grl_snam.demos`) as Python hosts of an Ariadne document.

    python -m grl_snam.ariadne live austin-freedrive     # the learned SDF policy, no route
    python -m grl_snam.ariadne live austin-learned       # A* spine + learned local control
    python -m grl_snam.ariadne live austin-patrol        # grounded A* patrol (baseline)
    python -m grl_snam.ariadne live austin-planner       # the surrogate planner
    python -m grl_snam.ariadne live austin-freedrive --plant humvee        # on a Jolt Humvee
    python -m grl_snam.ariadne live austin-freedrive --world generated     # in a generated world
    python -m grl_snam.ariadne live austin-freedrive --headless --frames 900 --log run.npz
    grl-snam ariadne live austin-freedrive --plant kinematic --arms trained,untrained,constant

Each demo runs unchanged: its ``setup()`` builds the scene and its ``step(dt)`` drives it, through
:class:`~grl_snam.ariadne._host.DemoHost` instead of VolRover3 or a bare window. The document
(``docs/live.ari``) adds the navigator's HUD, pause / sim-speed / camera controls and a soft
afternoon light, and the settings, worlds, panels and log of libcvc's multi-car template
(pycvc_gl.cars; libcvc's docs/CARS.md). On Austin the vehicle is a Humvee at its real size.

What each demo takes:

- **Settings** (libcvc's keys, set in ``init:``, on the sliders, with ``--set`` / ``--params`` or
  from Python). On GRL-SNAM's torch navigator the keys that mean the same thing are mapped onto
  it (``grl_snam.ariadne._cars``): austin-freedrive (a point navigator) takes
  ``nav.vehicle.vmax``, ``rr``, ``d_hat`` and ``nav.reach_tol``; austin-learned's corridor
  follower ``nav.vehicle.vmax``, ``rr`` and ``d_hat``. austin-patrol (a route played back) and
  austin-planner (its own coefficients) take none. On a plant every ``nav.*``, ``nav.vehicle.*``
  and ``nav_plant.*`` key applies, as libcvc reads it.
- **Plant**, ``nav_plant.vehicle`` (``--plant``): ``torch`` (the default) is the demo's own
  stepping. austin-freedrive also runs on any plant ``plant_host`` names (``kinematic``,
  ``humvee``, ``roboracer``, ``dynamic:humvee``, ...), as one of the document's own world's
  vehicles (pycvc_gl.cars' ``HostCars``): libcvc's navigator (nav@1, with the same CoefMLP policy,
  GRL-SNAM's ``grl-snam-weights`` exported to ``.cvcnav``, planning in its trained frame) drives
  it from the same start to the same goal, the world drawing it and running it on its clock. That
  needs ``HostCars(scale=)`` (libcvc after 4.0.17), and is refused without it. The others stay on
  their own stepping (:data:`REASONS` says why).
- **World**: the document's world node (``docs/live.ari``'s scene, :mod:`grl_snam.ariadne._world`),
  which libcvc's world runtime runs: Austin from its ``data:`` block by default. ``--world`` picks
  another of its worlds (``scene.world.source``: ``generated``, libcvc's terrain generator with the
  node's settings, or ``flat``, the walled square) and ``--uri`` loads another city into its
  ``data.city`` (``--bundle DIR`` is ``--uri DIR``). austin-freedrive drives in any of them, from a
  start to a goal picked far apart (``GRL_SNAM_START`` / ``GRL_SNAM_GOAL`` still set them). The
  others are Austin's.
- **Panels**: the coefficients (the policy's alpha, beta, gamma and the clearance) and the
  pictures around the vehicle: the signed distance with its predicted path, and where the wall
  barrier reaches (``rr`` + ``d_hat``; on a plant, the navigator's belief).
- **Headless**: ``--headless --log run.npz`` writes what libcvc's template writes, one row a frame
  (a plant run: one a tick); the exit code is 0, 1 when the run failed, 3 below
  ``--min-arrivals`` (1 for reaching the goal).
- **Arms** (``--arms trained,untrained,constant``, austin-freedrive on a plant): one vehicle of the
  document's world per arm (:func:`make_fleet`), each in a collision group of its own (they drive
  through one another) and its arm's colour, from the same start to the same goal, the world
  stepping them a navigator tick at a time; a Retarget (the button, or ``--retarget-at``) that
  moves every arm's goal on the same tick; and the Stats and Ledger windows
  (``docs/stats_panels.ari``). An arm is a bare name or
  ``grl-snam arms-eval``'s ``NAME=PATH.cvcnav|PATH.pt|const:...`` (:mod:`grl_snam.ariadne._arms`
  says what each bare name is, and what the windows show). ``--log`` then writes a run log
  (:mod:`grl_snam.learning.runlog`) that ``grl-snam ariadne replay`` plays back. The torch path
  refuses arms (:data:`TORCH_ARMS`).
- **Traces** (``--record-trace S.trace``, ``--replay-trace S.trace [--arms ...]``, with arms): the
  session as a world trace, its inputs recorded by the world clock's tick and replayed exactly, or
  with other policies to see where they part (:mod:`grl_snam.ariadne._trace`).

The learned demos need ``grl-snam-weights``, as ``grl-snam demo`` does. ``lab`` stays a VolRover3
demo. Needs pycvc-gl 3.7.12+ (libcvc's pycvc_gl.cars); with an older one it says what to install.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys

import numpy as np

from grl_snam.ariadne import _arms, _cars, _host, _trace, _world

DEMOS = {
    "austin-freedrive": ("grl_snam.demos.austin_freedrive", "the learned SDF navigator, no route"),
    "austin-learned": ("grl_snam.demos.austin_learned", "an A* spine + learned SDF control"),
    "austin-patrol": ("grl_snam.demos.austin_patrol", "a grounded A* street patrol"),
    "austin-planner": ("grl_snam.demos.austin_planner", "the surrogate planner, sparse obstacles"),
}
HUMVEE_DEMOS = ("austin-freedrive", "austin-learned", "austin-patrol")
#: The demos that take any world and any plant; the others are Austin's, on their own stepping.
ANYWHERE = ("austin-freedrive",)
#: Why the others stay on Austin and on their own stepping.
REASONS = {
    "austin-learned": "its A* spine and its corner start and goal are placed for Austin, and its "
                      "corridor follower is its own Python on the torch rollout",
    "austin-patrol": "it plays back an A* loop through six waypoints 430 m out on Austin, with no "
                     "navigator and no physics",
    "austin-planner": "it runs the surrogate planner on an analytic terrain of its own",
}  # fmt: skip
#: austin-freedrive's start and goal on Austin (austin_south).
AUSTIN_START, AUSTIN_GOAL = (-361.0, 114.0), (185.0, 50.0)
#: Where the HUD's readouts go (the navigator's NavMetrics), apart from libcvc's nav.* settings.
HUD = "hud"
#: The predicted path's length (navigator ticks) and how often it is worked out (frames).
PATH_STEPS, PATH_EVERY = 40, 15
#: Why the torch path runs no arms.
TORCH_ARMS = (
    "the torch path runs one policy: its demo's state is module-level "
    "(grl_snam.demos._common._STANDALONE holds the one demo a process runs), so a second arm "
    "would drive the first's; run the arms on a plant, each in its own libcvc sim_world "
    "(--plant kinematic, humvee, roboracer, dynamic:humvee)"
)
#: How often the arms' charts are rewritten (frames).
CHART_EVERY = 6
#: The follow camera's place, in car lengths behind and above the car it follows: low behind it,
#: or, over a city (a data world: Austin), nearly overhead, since a city's streets are narrower
#: than 4 car lengths and a camera that far back is inside the building behind the car.
CHASE = {"low": (4.0, 2.0), "city": (0.5, 12.0)}


def _args(p):
    p.add_argument("demo", choices=sorted(DEMOS), help="which live demo")
    p.add_argument("--bundle", default=None, help="a local Austin bundle: the same as --uri DIR")
    p.add_argument("--plant", default=None,
                   help="nav_plant.vehicle: torch (the demo's own stepping) or a plant libcvc's "
                        "plant_host names (austin-freedrive)")  # fmt: skip
    p.add_argument("--arms", default=None, metavar="A,B,...",
                   help="austin-freedrive on a plant: run these policies side by side, one "
                        "sim_world each: trained, untrained, constant, or NAME=PATH.cvcnav|"
                        "PATH.pt|const:... as grl-snam arms-eval takes them")  # fmt: skip
    p.add_argument("--arm", action="append", default=[], metavar="NAME=SPEC",
                   help="one more arm, as arms-eval's --arm (repeatable; after --arms)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0,
                   help="with --arms: the untrained arm's initialization and the Retarget goals")  # fmt: skip
    p.add_argument("--history", action="append", default=[], metavar="H.jsonl",
                   help="with --arms --log: a training history the arms come from, kept in the "
                        "run log's provenance with its sha256 (repeatable)")  # fmt: skip
    p.add_argument("--retarget-at", default=None, metavar="S,S,...",
                   help="with --arms: a Retarget at each of these sim times (s), as the button "
                        "does (to arms.goal, e.g. --set arms.goal=120,-40, else a drawn goal)")  # fmt: skip
    p.add_argument("--record-trace", default=None, metavar="S.trace",
                   help="austin-freedrive on the kinematic plant: record the session's inputs "
                        "(cvc.input_trace/v1) to replay it exactly; without --arms, one arm, the "
                        "trained policy")  # fmt: skip
    p.add_argument("--replay-trace", default=None, metavar="S.trace",
                   help="replay a recorded session tick for tick (its arms, or --arms: other "
                        "policies on the same inputs)")  # fmt: skip
    if _cars.HAS_CARS:
        _cars.C.add_args(p)


def _refuse(msg) -> int:
    print(f"grl-snam ariadne live: {msg}", file=sys.stderr)
    return 2


def start_and_goal(world, kind, uri):
    """austin-freedrive's start and goal: GRL_SNAM_START / GRL_SNAM_GOAL when set, Austin's on
    Austin, else two free points far apart in ``world``."""

    def env(name):
        v = os.environ.get(name)
        return tuple(float(c) for c in v.split(",")) if v else None

    if env("GRL_SNAM_START") and env("GRL_SNAM_GOAL"):
        return env("GRL_SNAM_START"), env("GRL_SNAM_GOAL")
    if kind == "data" and str(uri or _cars.C.AUSTIN).split("@")[0] == _cars.C.AUSTIN:
        return AUSTIN_START, AUSTIN_GOAL
    span = world.span
    pts = world.free_points(np.random.default_rng(0), 2, 4.0, 0.6 * span)
    return tuple(map(float, pts[0])), tuple(map(float, pts[1]))


def barrier_field(host, world):
    """``cost(X, Y)``: where the wall barrier acts, 1 at the footprint's edge falling to 0 at
    ``d_hat`` beyond it (``nav.vehicle.rr``, ``nav.vehicle.d_hat``, metres), on ``world``."""

    def cost(X, Y):
        rr = host.get_float("nav.vehicle.rr", 1.2)
        d_hat = max(host.get_float("nav.vehicle.d_hat", 3.0), 1e-6)
        r, c = world.cells(X, Y)
        return np.clip(1.0 - (world.sdf[r, c] - rr) / d_hat, 0.0, 1.0)

    return cost


def main(argv=None) -> int:
    if not _cars.HAS_CARS:
        return _refuse(f"needs {_cars.INSTALL}")
    args = _host.parse(argv, _args)
    given = list(argv) if argv is not None else sys.argv[1:]
    if (
        args.replay_trace
        and args.mode != "window"
        and not any(a.split("=")[0] == "--frames" for a in given)
    ):  # a replay steps a tick a frame and closes at the trace's end, not the host's default 30
        args.frames = 0
    demo = args.demo
    bundle = args.bundle or os.environ.get("GRL_SNAM_SCENE_BUNDLE") or None
    planner = demo == "austin-planner"
    if planner and args.log:
        return _refuse("austin-planner has no navigator state to log (" + REASONS[demo] + ")")
    arms = None
    retarget_at = []
    traced = args.record_trace or args.replay_trace
    if traced:
        if args.record_trace and args.replay_trace:
            return _refuse("--record-trace or --replay-trace, not both")
        if demo not in ANYWHERE:
            return _refuse(f"traces are austin-freedrive's, on a plant: {demo}: {REASONS[demo]}")
        if not _trace.HAS_TRACE:
            return _refuse(f"traces need {_trace.INSTALL}")
    trace = header = tmeta = None
    if args.replay_trace:
        try:
            trace, header, tmeta = _trace.read(args.replay_trace)
        except (RuntimeError, OSError, ValueError) as e:
            return _refuse(f"--replay-trace {args.replay_trace}: {e}")
        if not tmeta.get("arms"):
            return _refuse(f"--replay-trace {args.replay_trace}: not a grl-snam live session "
                           "(its header names no arms)")  # fmt: skip
    if args.arms or args.arm or traced:
        if demo not in ANYWHERE:
            return _refuse(f"--arms is austin-freedrive's, on a plant: {demo}: {REASONS[demo]}")
        try:
            if args.arms or args.arm:
                arms = _arms.parse_arms(args.arms, args.arm)
            elif trace is not None:  # the recorded arms, as they were resolved
                fields = set(_arms.Arm.__dataclass_fields__) - {"path", "sha256", "key"}
                arms = [_arms.Arm(**{k: v for k, v in a.items() if k in fields})
                        for a in tmeta["arms"]]  # fmt: skip
            else:
                arms = _arms.parse_arms("trained")
            retarget_at = sorted(float(t) for t in (args.retarget_at or "").split(",") if t.strip())
        except ValueError as e:
            return _refuse(f"--arms: {e}")
    host = _host.open_host("live.ari", "live", args, load=False)
    _host.load_document(host, "live.ari")
    _world.apply_settings(host, args, {"nav_plant.vehicle": args.plant},
                          bundle=None if planner else bundle)  # fmt: skip
    player = None
    if trace is not None:  # the recorded settings over the document's, the clock in replay mode
        player = _trace.Player(host, trace, header, tmeta)
        player.rewind()
    kind = _world.source(host)
    plant = host.get("nav_plant.vehicle", "torch") or "torch"
    if demo not in ANYWHERE and (kind != "data" or args.uri):
        host.close()
        return _refuse(f"{demo} runs on Austin only: {REASONS[demo]}")
    if demo not in ANYWHERE and plant != "torch":
        host.close()
        return _refuse(f"{demo} runs on its own stepping only (--plant torch): {REASONS[demo]}")
    if arms is not None and plant == "torch":
        host.close()
        return _refuse(f"--arms: {TORCH_ARMS}")
    host.set("demo.title", f"{demo}: {DEMOS[demo][1]}")
    world = None
    if not planner:
        try:
            world = _world.world(host)
        except RuntimeError as e:
            host.close()
            return _refuse(str(e))
    if arms is not None:
        return run_arms(host, args, world, plant, kind, arms, retarget_at, replay=player)
    if plant != "torch":
        return run_on_plant(host, args, world, plant, kind)
    return run_demo(host, args, demo, world, kind)


# ── a demo on its own stepping ─────────────────────────────────────────────────────────────────


def run_demo(host, args, demo, world, kind) -> int:
    """The demo's ``setup()`` and ``step(dt)``, with the settings mapped onto its navigator and the
    panels and log around it."""
    from grl_snam.demos import _common

    C = _cars.C
    module = importlib.import_module(DEMOS[demo][0])
    drawn = host.mode != "headless"
    endpoints = {}  # the demo reads its start and goal from these while it sets up
    if demo in ANYWHERE and world is not None:
        start, goal = start_and_goal(world, kind, _world.city_uri(host))
        endpoints = {"GRL_SNAM_START": f"{start[0]},{start[1]}",
                     "GRL_SNAM_GOAL": f"{goal[0]},{goal[1]}"}  # fmt: skip
    city = None if world is None else _world.city(host, world)
    demo_host = _host.DemoHost(host, city=city, metrics_prefix=HUD)
    log = C.CarsLog() if args.log else None
    st = {"settings": None, "coef": {}, "series": {"clearance": [], "speed": []}, "path": None,
          "prev": None, "heading": 0.0, "t": 0.0, "frame": 0, "error": None, "reached": False}  # fmt: skip

    @host.watch("view.camera")
    def _camera(mode):
        if mode == "orbit" and drawn:
            import pycvc_gl

            host.camera.setMode(pycvc_gl.CameraController.Mode_Orbit)

    @host.on_frame
    def _settings(dt):  # before the demo's step: the tree's settings on its navigator
        if st["settings"] is not None:
            st["settings"].apply()

    _common._STANDALONE = demo_host  # current_host() hands the demo this host
    try:
        saved = {k: os.environ.get(k) for k in endpoints}
        os.environ.update(endpoints)
        try:
            module.setup()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        nav = getattr(module, "navigator", lambda: None)()
        if nav is not None:
            st["settings"] = _cars.TorchSettings(host, [nav], getattr(module, "SETTINGS", None))
            st["settings"].seed()
        if drawn and demo in HUMVEE_DEMOS:  # the demo's box -> a Humvee, posed by its VehiclePose
            model = _host.humvee_model(host, bundle=_host.bundle_or_none(args.bundle))
            _host.add_vehicle(host, "agent0", model)
        # The published policy's metric (scale 1/300) lets it drive at up to 270 m/s on Austin,
        # so the chase sits well back and catches up quickly.
        host.set_many(
            {"back": 40.0, "height": 16.0, "look_ahead": 8.0, "look_up": 2.0, "cam_tau": 0.04,
             "pos_tau": 0.03},
            prefix="viewers.main.camera.track",
        )  # fmt: skip
        demo_host.run(module.step)  # the demo's step, every frame

        @host.on_frame
        def _panels(dt):  # after it: what it published, as plots, pictures and the log
            try:
                panels(host, args, module, demo_host, world, st, log, dt)
            except Exception as e:  # noqa: BLE001 - a failure ends the run with its reason
                import traceback

                traceback.print_exc()
                st["error"] = str(e)
                host.request_close()

        host.run(fps=30, frames=args.frames or None)
        if args.png and drawn:
            host.snapshot(args.png)
        arrivals = int(st["reached"])
        if log is not None:
            path = C.save_log(log, host, args.log, demo=demo, world=world.info if world else None,
                              plant="torch", arrivals=arrivals, error=st["error"])  # fmt: skip
            print(f"live: {len(log)} frames to {path}")
        code = host.exit_code()
        return C.exit_code(code, error=st["error"], arrivals=arrivals,
                           min_arrivals=args.min_arrivals, who="live")  # fmt: skip
    finally:
        _common._STANDALONE = None
        host.close()


def panels(host, args, module, demo_host, world, st, log, dt):
    C = _cars.C
    m = demo_host.last_metrics
    for key, field in (("clearance", f"{HUD}.clearance_m"), ("speed", f"{HUD}.speed_mps")):
        v = host.get_float(field)
        if v == v:  # not NaN
            st["series"][key] = (st["series"][key] + [v])[-240:]
            host.set_series(f"series.{key}", st["series"][key])
    if m is None or world is None:
        return
    st["frame"] += 1
    if not host.get_bool("view.paused"):
        st["t"] += dt * max(host.get_float("view.speed", 1.0), 0.0)
    if st["prev"] is not None and math.hypot(m.x - st["prev"][0], m.y - st["prev"][1]) > 1e-3:
        st["heading"] = math.atan2(m.y - st["prev"][1], m.x - st["prev"][0])
    st["prev"] = (m.x, m.y)
    heading = m.heading_rad if m.heading_rad else st["heading"]
    coeffs = {}
    if st["settings"] is not None:  # a navigator's demo: its policy's coefficients
        coeffs = {"alpha": [m.alpha], "beta": [m.beta], "gamma": [m.gamma],
                  "clearance": [m.clearance_m]}  # fmt: skip
        C.plot_coefficients(host, st["coef"], coeffs, 0)
    length, width, wheelbase = _cars.humvee_sizes()
    s = C.state_from(world, [m.x], [m.y], [heading], [m.speed_mps], [[m.goal_x, m.goal_y]],
                     t=st["t"], tick=st["frame"], dt=dt, reach=host.get_float("nav.reach_tol", 0.0) or 7.26,
                     driving="torch", length=length, width=width, wheelbase=wheelbase,
                     nav=coeffs)  # fmt: skip
    st["reached"] = st["reached"] or bool(m.reached)
    want_path = host.get_bool("show.plans", True) and hasattr(module, "predicted_path")
    if want_path and (st["path"] is None or st["frame"] % PATH_EVERY == 1):
        st["path"] = module.predicted_path(PATH_STEPS)
    size = C.raster_size(host, length)
    cost = barrier_field(host, world) if st["settings"] is not None else None
    if log is not None:
        log.record(s)
        log.coeffs(coeffs, 1)
        every = max(1, args.raster_every)
        if st["frame"] % every == 1 or every == 1:
            r = C.raster_arrays(world, s, 0, size, cost=cost)
            out = np.full((PATH_STEPS, 2), np.nan, np.float32)
            if st["path"]:
                p = np.asarray(st["path"], float)[:PATH_STEPS]
                out[: len(p)] = p
            log.raster(s.t, plan=out, **r)
    if host.mode != "headless" and host.frame_count % 4 == 0:
        r = C.raster_arrays(world, s, 0, size, cost=cost)
        for name, img in C.raster_pictures(r, s, 0, size, path=st["path"]).items():
            host.publish_image(name, img)


# ── austin-freedrive on a plant ────────────────────────────────────────────────────────────────


def run_on_plant(host, args, world, plant, kind) -> int:
    """austin-freedrive on a plant: one of the document's own world's vehicles (live.ari's
    ``world: vehicles:``, pycvc_gl.cars' HostCars) on ``plant``, from the demo's start to its goal,
    libcvc's navigator driving it with GRL-SNAM's published policy in the frame it was trained in.
    The world draws it and runs it on its clock, from its tick 0 (:func:`fresh_world`): headless,
    lockstep, a navigator tick a frame; drawn, on the clock, View's pause and speed its own. The log
    has a row for each tick the world has stepped."""
    from grl_snam.ariadne.cars import grl_policy

    C = _cars.C
    why = _cars.plant_why()
    if why:
        host.close()
        return _refuse(f"--plant {plant}: {why}")
    path, scale = grl_policy()
    start, goal = start_and_goal(world, kind, _world.city_uri(host))
    drawn = host.mode != "headless"
    try:
        fresh_world(host)  # paused: headless, the ticks this asks for, one a frame (lockstep)
        cars = C.HostCars(host, 1, plant, navigator=True, nav_weights=path, prefix=host.prefix,
                          starts=[start], goals=[goal], scale=scale)  # fmt: skip
    except RuntimeError as e:
        host.close()
        return _refuse(f"--plant {plant}: {e}")
    log = C.CarsLog() if args.log else None
    st = {"cars": cars, "world": world, "nodes": [], "tracks": [[]], "paths": None,
          "camera": None, "coef": {}, "series": {"clearance": [], "speed": []}, "error": None,
          "d0": None, "reached": False, "t": None}  # fmt: skip
    host.set("demo.title", f"austin-freedrive on {plant}: libcvc's navigator, GRL-SNAM's policy")
    if log is not None:
        log.meta.update(world=world.info, demo="austin-freedrive", plant=plant, nav_weights=path,
                        nav_scale=cars.scale, start=start, goal=goal)  # fmt: skip
    if drawn:
        host.lab.add_markers("start", [(start[0], start[1], world.z(*start) + 1.0)],
                             color=(0.15, 0.85, 0.25))  # fmt: skip
        host.lab.add_markers("goal", [(goal[0], goal[1], world.z(*goal) + 1.0)],
                             color=(0.95, 0.80, 0.10))  # fmt: skip

    @host.on_frame
    def tick(dt):
        # The world has run this frame's ticks before this: the state is theirs.
        try:
            if drawn:  # the world's clock: View's pause and speed
                host.set("sim.paused", "1" if host.get_bool("view.paused") else "0")
                host.set("sim.speed", f"{max(host.get_float('view.speed', 1.0), 0.0):g}")
            s = cars.step_navigator()
            ticked = st["t"] is not None and s.t > st["t"]  # not the start: the state before
            st["t"] = s.t
            if log is not None and ticked:
                log.record(s, cars.last_command)
                log.coeffs(s.nav, s.n)
                every = max(1, args.raster_every)
                if cars.tick % every == 1 or every == 1:
                    log.raster(s.t, **belief_rasters(host, cars, s))
            if not drawn:
                step_world(host)  # the next frame's tick
            st["reached"] = st["reached"] or bool(s.reached[0])
            st["d0"] = st["d0"] or float(s.goal_dist[0]) or 1.0
            m = plant_metrics(cars, s, st["d0"])
            _host.publish_metrics(host, m, prefix=HUD)
            for key, v in (("clearance", m.clearance_m), ("speed", m.speed_mps)):
                st["series"][key] = (st["series"][key] + [v])[-240:]
                host.set_series(f"series.{key}", st["series"][key])
            coeffs = {k: s.nav[k] for k in ("alpha", "beta", "gamma", "clearance") if k in s.nav}
            if coeffs:
                C.plot_coefficients(host, st["coef"], coeffs, 0)
            if drawn:
                if host.frame_count % 4 == 0:
                    size = C.raster_size(host, s.length[0])
                    r = belief_rasters(host, cars, s)
                    for name, img in C.raster_pictures(r, s, 0, size).items():
                        host.publish_image(name, img)
                C.update_scene(host, cars, st)
        except Exception as e:  # noqa: BLE001 - a failure ends the run with its reason
            import traceback

            traceback.print_exc()
            st["error"] = str(e)
            host.request_close()

    host.run(fps=30, frames=args.frames or None)
    if args.png and drawn:
        host.snapshot(args.png)
    arrivals = int(st["reached"])
    if log is not None:
        out = C.save_log(log, host, args.log, arrivals=arrivals, error=st["error"])
        print(f"live: {len(log)} ticks to {out}")
    s = cars.state()
    print(f"live: austin-freedrive on {s.driving} ({kind}), {s.t:.1f} s, "
          f"{float(s.goal_dist[0]):.0f} m to go")  # fmt: skip
    code = host.exit_code()
    host.close()
    return C.exit_code(code, error=st["error"], arrivals=arrivals, min_arrivals=args.min_arrivals,
                       who="live")  # fmt: skip


def plant_metrics(cars, s, d0):
    """The HUD's NavMetrics for the one vehicle of ``cars`` (state ``s``), ``d0`` m from its goal
    at the start."""
    from grl_snam.metrics import NavMetrics

    nav = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in s.nav.items()}
    gx, gy = (float(c) for c in s.goal[0])
    return NavMetrics(step=cars.tick, x=float(s.x[0]), y=float(s.y[0]), goal_x=gx, goal_y=gy,
                      goal_dist_m=float(s.goal_dist[0]),
                      clearance_m=nav.get("clearance", 0.0) / cars.scale,
                      speed_mps=float(s.speed[0]), alpha=nav.get("alpha", 0.0),
                      beta=nav.get("beta", 0.0), gamma=nav.get("gamma", 0.0),
                      mode="arrived" if s.reached[0] else "seek",
                      progress=max(0.0, 1.0 - float(s.goal_dist[0]) / d0),
                      reached=bool(s.reached[0]), heading_rad=float(s.heading[0]),
                      plant={"name": s.driving} if _plant_of(cars) == "kinematic" else None)  # fmt: skip


def _plant_of(cars) -> str:
    """The plant the first vehicle of ``cars`` drives on: a HostCars' entity's, a sim_world's
    plant_host's."""
    plants = getattr(cars, "plants", None)
    return plants[0] if plants else cars.host.kind()


def belief_rasters(host, cars, s):
    """The rasters around the vehicle of ``cars`` (a ``HostCars``): its signed distance, and its
    navigator's belief as the second picture (libcvc after 4.0.17), on the grid that navigator
    plans on (``cars.world``)."""
    b = cars.belief() if hasattr(cars, "belief") else None
    size = _cars.C.raster_size(host, s.length[0])
    return _cars.C.raster_arrays(cars.world, s, 0, size,
                                 belief=None if b is None else np.asarray(b))  # fmt: skip


# â”€â”€ austin-freedrive's arms, side by side â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def quanta() -> int:
    """The world clock's quanta in one navigator tick (``pycvc_gl.cars.DT``): what
    ``step_world`` is given for a tick."""
    C = _cars.C
    return max(1, int(round(C.DT / C.QUANTUM)))


def fresh_world(host) -> None:
    """The host's world as at its tick 0, from outside a frame: every entity gone, its clock and
    physics started again (``AriApp.restart_world``), paused, and one frame to anchor it on the
    clock. A run on the world's vehicles starts here, so a run, its trace's replay and each
    checkpoint the scrubber deploys start from the same world."""
    ents = host.entities
    for d in ents.list():
        ents.despawn(int(d["id"]))
    host.set("sim.paused", "1")
    host.runtime.restart_world()
    host.step(1.0 / 60.0)


def run_arms(host, args, world, plant, kind, arms, retarget_at=(), replay=None) -> int:
    """Each arm a vehicle of the document's own world on ``plant`` (:func:`make_fleet`: one
    ``HostCars`` per arm, in a collision group of its own), from the demo's start to its goal: the
    world draws them, each in its arm's colour, and steps them together a navigator tick at a time
    (:func:`step_world`), each tick recorded (:mod:`grl_snam.ariadne._arms`); the Retarget, the
    Stats and Ledger windows, the HUD and the rasters around the arm the camera follows.

    With ``--record-trace`` the session is recorded as a world trace (:class:`~grl_snam.ariadne.
    _trace.Recorder`); with ``replay`` (a :class:`~grl_snam.ariadne._trace.Player`, rewound) a
    trace is played back on the host's world, a tick a frame."""
    import tempfile

    from grl_snam.demos._common import SimPacer

    C = _cars.C
    why = _cars.plant_why()
    if why:
        host.close()
        return _refuse(f"--arms: {why}")
    meta = replay.meta if replay is not None else {}
    seed = int(meta.get("seed", args.seed))
    if replay is not None and meta.get("start") and meta.get("goal"):
        start, goal = tuple(meta["start"]), tuple(meta["goal"])
    else:
        start, goal = start_and_goal(world, kind, _world.city_uri(host))
    try:
        scale = _arms.resolve(arms, tempfile.mkdtemp(prefix="grl-snam-arms-"), seed=seed)
    except (RuntimeError, ValueError, OSError) as e:
        host.close()
        return _refuse(f"--arms: {e}")
    if replay is not None:  # the trace's frame: a world trace does not record the nav scale
        scale = float(meta.get("scale", scale))
    S = {}  # the arms and the run, which a seek backwards in a replay makes again

    def build():
        S["fleet"] = make_fleet(host, plant, arms, start, goal, seed=seed, scale=scale)
        S["run"] = _arms.ArmsRun(arms, start=start, goal=goal, seed=seed, dt=C.DT, scale=scale,
                                 world=world.info, plant=plant)  # fmt: skip
        begin_stats(host, S["fleet"], arms, world.kind, seed)

    rec = None
    try:
        fresh_world(host)
        if args.record_trace:  # before the spawns: they are the trace's first events
            try:
                rec = _trace.Recorder(host, args.record_trace, world_id=f"grl-snam:{kind}",
                                      seed=seed, meta=trace_meta(arms, start, goal, seed, plant,
                                                                 scale, world))  # fmt: skip
            except (RuntimeError, ValueError) as e:
                host.close()
                return _refuse(f"--record-trace: {e}")
        build()
    except RuntimeError as e:
        host.close()
        return _refuse(f"--arms: {e}")
    recorded = [a.get("sha256") for a in meta.get("arms", [])]
    same = replay is not None and recorded == [a.sha256 for a in arms]
    if replay is not None and not same:
        print("live: the replay's arms run other policies than the recorded ones: the trace shows "
              "where the trajectories part", file=sys.stderr)  # fmt: skip
    rng = np.random.default_rng(seed + 1)
    radius = 0.5 * float(S["fleet"][0].width[0])
    st = {"pending": None, "due": list(retarget_at), "nodes": [], "tracks": [[] for _ in arms],
          "world": world, "camera": None, "follow": None, "coef": {},
          "series": {"clearance": [], "speed": []}, "error": None, "pacer": SimPacer(),
          "d0": None, "modeled": None, "seek": None, "pos": None, "rebuild": None,
          "stepped": False, "cars": False}  # fmt: skip
    drawn = host.mode != "headless"
    charts = hasattr(host, "set_plot")
    q = quanta()  # a tick of the world's clock
    host.set_many({"on": "1", "live": "0" if replay is not None else "1",
                   "names": "\n".join(a.name for a in arms), "status": "", "plant": plant,
                   "scale": f"{scale:.6g}", "seed": str(seed)}, prefix="arms")  # fmt: skip
    for key in ("view.arm", "ledger.agent"):
        if host.get(key, "") not in [a.name for a in arms]:
            host.set(key, arms[0].name)
    how = " (recording)" if rec else (" (a replay)" if replay is not None else "")
    host.set("demo.title", f"austin-freedrive on {plant}: {len(arms)} arms, "
                           f"{', '.join(a.name for a in arms)}{how}")  # fmt: skip

    def goal_moved(to):
        """The bookkeeping of a goal every arm's vehicle now has: each arm's collector armed again
        (a new leg), the run's legs and the status."""
        run = S["run"]
        begin_stats(host, S["fleet"], arms, world.kind, seed)
        run.retarget(to)
        host.set("arms.status", f"leg {len(run.legs)}: every arm to ({to[0]:.0f}, {to[1]:.0f}), "
                                f"from tick {run.tick}")  # fmt: skip

    def retarget(to=None):
        """Every arm's goal moves to ``to`` (else a drawn one) from the next tick: the world's
        ``set_goal`` on each arm's vehicle (a trace records each as ``entity.goal``)."""
        fleet = S["fleet"]
        pos = [(c.state().x[0], c.state().y[0]) for c in fleet]
        if to is None:
            to = _arms.draw_goal(world, rng, pos, 2.0 * radius)
        else:
            why = _arms.check_goal(world, to[0], to[1], radius)
            if why:
                host.set("arms.status", f"not there: {why}")
                return
        to = (float(to[0]), float(to[1]))
        for cars in fleet:
            if not host.entities.set_goal(cars.ids[0], to[0], to[1]):
                raise RuntimeError(f"the world refused a goal: {host.entities.why()}")
        goal_moved(to)

    def apply_due():
        """A replay's records due at this tick: the sets go to the tree, the events to the world.
        The start tick's events are the arms' spawns and first goals, which :func:`make_fleet` has
        made (with this replay's arms); a later goal is a Retarget's."""
        moved = None
        for e in replay.due():
            if replay.tick() == replay.start_tick:
                continue
            host.runtime.apply_trace_event(e)
            if e.name == "entity.goal":
                moved = tuple(float(v) for v in json.loads(e.args)["goal"])
        if moved is not None:
            goal_moved(moved)

    def press():  # the Retarget button: to arms.goal when it names a point, else a drawn one
        st["pending"] = _arms.parse_point(host.get("arms.goal")) or "draw"

    def restart():  # a replay from its start again: the world loaded again, the trace rewound
        st["seek"] = 0

    host.on("arms_retarget", press)
    host.on("arms_seek", lambda: None)  # a click on a chart: a live run has no play head to move
    host.on("trace_restart", restart)
    if rec is not None or replay is not None:
        host.set_many({"on": "1", "mode": "replay" if replay is not None else "record",
                       "file": str(args.replay_trace or args.record_trace)}, prefix="trace")  # fmt: skip

    def mark_start():
        if drawn:
            host.lab.add_markers("start", [(start[0], start[1], world.z(*start) + 1.0)],
                                 color=(0.15, 0.85, 0.25))  # fmt: skip

    mark_start()

    def due_now(dt) -> bool:
        """A tick falls due this frame (live): at View's speed, one a frame at most."""
        if host.get_bool("view.paused"):
            return False
        return st["pacer"].ticks(dt, C.DT, max(host.get_float("view.speed", 1.0), 0.0)) > 0

    def rebuild() -> bool:
        """A seek back, a step a frame: the document loaded again (so the world's entities are
        numbered from 1 again), the trace's settings, the world once it is there, started again at
        tick 0, and the arms spawned again. True once the replay can go on."""
        stage = st["rebuild"]
        if stage == "load":
            _host.load_document(host, "live.ari")  # at the frame's end
            st["rebuild"] = "settings"
        elif stage == "settings":
            _world.apply_settings(host, args, {"nav_plant.vehicle": plant})
            replay.rewind()
            st["rebuild"] = "world"
        elif stage == "world":
            if _world.ready(host) and host.entities.grid() is not None:
                host.runtime.restart_world()
                st["rebuild"] = "spawn"
        elif stage == "spawn":
            build()
            st.update(
                rebuild=None,
                tracks=[[] for _ in arms],
                nodes=[],
                modeled=None,
                camera=None,
                follow=None,
                legend=None,
            )  # the scene's nodes went with it
            mark_start()
            return True
        return False

    def replay_frame(dt) -> bool:
        """The trace's tick this frame: the world has stepped to it (the hash compared), the run
        records it and the records due at it are applied; then the next tick is asked for, at
        the sim speed, or straight on headless or to a seek's target. A seek back loads the
        document again and runs from tick 0. False while a seek back is still rebuilding."""
        total = max(replay.end_tick - replay.start_tick, 1)
        if st["rebuild"] is not None:  # the play head is the seek's until it is rebuilt
            if not rebuild():
                return False
        else:
            pos = host.get_float("play.pos", math.nan)
            if math.isfinite(pos) and st["pos"] is not None and abs(pos - st["pos"]) > 1e-6:
                st["seek"] = replay.start_tick + round(pos * total)
            if st["seek"] is not None and st["seek"] < replay.tick():
                st.update(rebuild="load", stepped=False)
                return False
        if st["stepped"]:
            st["stepped"] = False
            if not replay.done():
                replay.verify(lambda: _trace.state_hash(host))
            record_arms(host, S["fleet"], S["run"])
        apply_due()
        if replay.done():  # the end's hash is the state after the last tick's records
            replay.verify(lambda: _trace.state_hash(host))
        if st["seek"] is not None and replay.tick() >= st["seek"]:
            st["seek"] = None
        if st["seek"] is not None or (host.mode == "headless"
                                      and not host.get_bool("view.paused")):  # fmt: skip
            go = True
        else:
            go = due_now(dt)
        if go and not replay.done():
            replay.step(q)
            st["stepped"] = True
        done = (replay.tick() - replay.start_tick) / total
        host.set("play.pos", round(min(done, 1.0), 6))
        st["pos"] = host.get_float("play.pos", 0.0)
        first = replay.first_divergence()
        host.set("trace.status", f"tick {replay.tick()} of {replay.end_tick}, "
                 f"{replay.compared} hashes compared, "
                 + ("all matched" if first is None else f"departs at tick {first}"))  # fmt: skip
        if (replay.done() and not st["stepped"] and host.mode == "headless"
                and not host.get_bool("view.paused")):  # fmt: skip
            host.request_close()
        return True

    @host.on_frame
    def tick(dt):
        # The world has run the tick the last frame asked for before this: the state is its.
        try:
            if replay is not None:
                if not replay_frame(dt):
                    return
            else:
                run = S["run"]
                if st["stepped"]:
                    st["stepped"] = False
                    if rec is not None:  # the state the step left, before this tick's verbs
                        rec.check()
                    record_arms(host, S["fleet"], run)
                if st["pending"] is not None:  # between ticks: every arm's goal moves at once
                    to, st["pending"] = st["pending"], None
                    retarget(None if to == "draw" else to)
                if st["due"] and run.tick * C.DT >= st["due"][0] - 1e-9:
                    st["due"].pop(0)
                    retarget(_arms.parse_point(host.get("arms.goal")))
                if due_now(dt):
                    step_world(host)  # the next frame's tick
                    st["stepped"] = True
                if rec is not None:
                    host.set("trace.status", f"recording: tick {rec.tick()}, {run.tick} steps")
            fleet, run = S["fleet"], S["run"]
            publish_arms(host, run, fleet, st, charts)
            if drawn:
                states = [c.state() for c in fleet]
                poses = [(s.x[0], s.y[0], s.heading[0]) for s in states]
                sizes = [(s.length[0], s.width[0], s.wheelbase[0]) for s in states]
                update_ghosts(host, st, world, run.arms, poses, sizes, run.goal,
                              run.index(host.get("view.arm", "")),
                              presets=[c.preset[0] for c in fleet])  # fmt: skip
        except Exception as e:  # noqa: BLE001 - a failure ends the run with its reason
            import traceback

            traceback.print_exc()
            st["error"] = str(e)
            host.request_close()

    host.run(fps=30, frames=args.frames or None)
    run = S["run"]
    if args.png and drawn:
        host.snapshot(args.png)
    if rec is not None and st["error"] is None:
        final = rec.finish()
        print(f"live: the session, {rec.tick()} ticks of the world's clock, to {rec.path} (final "
              f"{final[:19]}...)")  # fmt: skip
    if args.log:
        out = run.save(args.log, history=args.history or None, error=st["error"],
                       arrivals=run.arrivals, **world_meta(host))  # fmt: skip
        print(f"live: {len(run)} ticks of {len(arms)} arms to {out}")
    for row in run.stats_rows():
        print(f"live: {row['arm']:>12}: clearance {row['clear_min']} / {row['clear_mean']} m, "
              f"{row['pen']} penetrating, {row['path']} m in {row['elapsed']} s, "
              f"{row['ms']} ms/tick, reached {row['reached']}")  # fmt: skip
    code = host.exit_code()
    host.close()
    if replay is not None and st["error"] is None:
        first = replay.first_divergence()
        if first is None and replay.done() and not replay.matched():  # the end's hash missing
            first = replay.end_tick
        if first is None:
            print(f"live: the replay matches the trace: {replay.compared} hashes, "
                  f"{len(run)} steps")  # fmt: skip
        else:
            print(f"live: the replay departs from the trace at tick {first}"
                  + ("" if same else " (other policies than the recorded ones)"))  # fmt: skip
            if same:
                st["error"] = f"the replay departs from the trace at tick {first}"
    return C.exit_code(code, error=st["error"], arrivals=run.arrivals,
                       min_arrivals=args.min_arrivals, who="live")  # fmt: skip


def trace_meta(arms, start, goal, seed, plant, scale, world) -> dict:
    """What a trace's header keeps for the port beside libcvc's own: the arms (each one's spec
    and its ``.cvcnav``'s sha256), the start, the goal, the seed, the plant, the frame (``scale``:
    the world's navigators' nav scale, which a world trace does not record itself), the world's
    description and the GRL-SNAM build."""
    from grl_snam.learning.runlog import provenance

    return {"demo": "austin-freedrive", "arms": [a.describe() for a in arms], "seed": int(seed),
            "start": [float(start[0]), float(start[1])], "goal": [float(goal[0]), float(goal[1])],
            "plant": plant, "scale": float(scale), "world": world.info,
            "provenance": provenance()}  # fmt: skip


def make_fleet(host, plant, arms, start, goal, *, seed=0, scale=_arms.POLICY_SCALE) -> list:
    """One ``pycvc_gl.cars.HostCars`` per arm: a vehicle of the host's world on ``plant``, from
    ``start`` to ``goal``, its navigator (nav@1) driving it with the arm's policy (its ``.cvcnav``;
    the arm's ``key`` is its sha256) in the arm's colour. Each arm is in a collision group of its
    own (the j-th arm's is j + 1): the arms drive through one another, and each has a navigator of
    its own, so its ``nav_stats`` are its own. Every navigator plans at ``scale`` (nav's normalized
    units per metre, the policy's frame). Make it at the world's tick 0 (:func:`fresh_world`)."""
    C = _cars.C
    fleet = []
    for j, a in enumerate(arms):
        cars = C.HostCars(host, 1, plant, seed=seed, navigator=True, starts=[start], goals=[goal],
                          nav_weights=a.path, sha256=a.sha256, collision_group=j + 1,
                          prefix=host.prefix, color=_arms.slot_rgb(a.slot), scale=scale)  # fmt: skip
        a.key = f"sha256:{a.sha256}"
        fleet.append(cars)
    return fleet


def begin_stats(host, fleet, arms, scene: str, seed: int) -> None:
    """Every arm's ``nav_stats`` collector armed from where it stands, to its current goal (the
    world's ``begin_nav_stats`` on its navigator)."""
    ents = host.entities
    for a, cars in zip(arms, fleet, strict=True):
        if not ents.begin_nav_stats(cars.ids[0], 0.10, 0.20, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    scene, int(seed), a.name):  # fmt: skip
            raise RuntimeError(f"{a.name}'s nav_stats: {ents.why()}")


def step_world(host) -> None:
    """One navigator tick of the host's world, run at its next frame (the world paused)."""
    host.runtime.step_world(quanta())


def record_arms(host, fleet, run) -> None:
    """The tick the world has just stepped, recorded in ``run`` (an :class:`~grl_snam.ariadne.
    _arms.ArmsRun`) for every arm: its pose, its drive telemetry and its leg's ``nav_stats``. One
    world ticks every arm's navigator together, so no arm has a wall time of its own: ``ms`` is
    NaN (the Stats window's ms reads n/a)."""
    ents = host.entities
    tel = ents.drive_telemetry() or {}
    rows = {int(i): k for k, i in enumerate(np.asarray(tel.get("id", []), np.int64).reshape(-1))}
    for j, cars in enumerate(fleet):
        s = cars.state()
        i = cars.ids[0]
        k = rows.get(i)
        one = {} if k is None else {f: float(np.asarray(v, float).reshape(-1)[k])
                                    for f, v in tel.items() if f != "id"}  # fmt: skip
        ns = ents.nav_stats(i)
        run.record(j, x=s.x[0], y=s.y[0], heading=s.heading[0], speed=s.speed[0], goal=s.goal[0],
                   ms=math.nan, size=(s.length[0], s.width[0], s.wheelbase[0]), tel=one,
                   nav_stats=None if ns is None else json.loads(ns))  # fmt: skip
    run.end_tick()


def world_meta(host) -> dict:
    """What a run log keeps to rebuild the world and the settings: ``run`` (the document's world on,
    the city its data.city holds and the grid's crop: :func:`grl_snam.ariadne._world.record`),
    ``world_keys`` (the generated_world node's ``world.*``) and ``settings`` (``nav.*``,
    ``nav_plant.*``)."""
    C = _cars.C
    return {
        "run": _world.record(host),
        "world_keys": _world.world_keys(host),
        "settings": {d["path"]: d["value"] for d in C.settings(host.app, host.prefix)},
    }


def set_rows(host, key, rows, last=None) -> None:
    """``host.set_table(key, rows)``; with ``last`` (a dict the caller keeps: what this wrote at
    each key before), only the cells that changed when the rows and their columns are the same as
    last time, as a play head moving through a run log has them (set_table rewrites the whole
    subtree)."""
    prev = last.get(key) if last is not None else None
    if (
        prev is not None
        and len(prev) == len(rows)
        and all(r.keys() == q.keys() for r, q in zip(rows, prev, strict=True))
    ):
        for i, (r, q) in enumerate(zip(rows, prev, strict=True)):
            for c, v in r.items():
                if v != q[c]:
                    host.set(f"{key}.{i}.{c}", v)
    else:
        host.set_table(key, rows)
    if last is not None:
        last[key] = [dict(r) for r in rows]


def publish_tables(host, tables, plant_rows, agent_name, plant_name, last=None):
    """The Stats and Ledger windows' tables (:func:`grl_snam.ariadne._arms.panel_tables`), and the
    plant ledger of the arm the Agent combo picks. ``last``: as :func:`set_rows`'s."""
    for key, rows in tables.items():
        set_rows(host, key, rows, last)
    set_rows(host, "ledger.plant", plant_rows, last)
    applies = sum(r["value"] != "n/a" for r in plant_rows)
    host.set("ledger.plant_note", f"{agent_name} on {plant_name}: "
             + (f"{applies} of {len(plant_rows)} items apply" if applies else
                "no item applies (a physics plant feeds them)"))  # fmt: skip


def publish_charts(host, charts):
    """The charts (pycvc_gl's chart:, libcvc 3.7.14): ``charts`` as
    :func:`grl_snam.ariadne._arms.chart_series` gives them."""
    for key, (series, marks) in charts.items():
        host.set_plot(key, series, markers=marks)


def publish_arms(host, run, fleet, st, charts):
    """The Stats and Ledger windows' rows and charts, and the HUD, plots and rasters of the arm the
    camera follows."""
    C = _cars.C
    k = run.index(host.get("view.arm", ""))
    if st["follow"] != k:  # another arm's plots start afresh
        st["follow"], st["coef"], st["d0"] = k, {}, None
        st["series"] = {"clearance": [], "speed": []}
    cars = fleet[k]
    s = cars.state()
    st["d0"] = st["d0"] or float(s.goal_dist[0]) or 1.0
    m = plant_metrics(cars, s, st["d0"])
    _host.publish_metrics(host, m, prefix=HUD)
    for key, v in (("clearance", m.clearance_m), ("speed", m.speed_mps)):
        st["series"][key] = (st["series"][key] + [v])[-240:]
        host.set_series(f"series.{key}", st["series"][key])
    coeffs = {c: s.nav[c] for c in ("alpha", "beta", "gamma", "clearance") if c in s.nav}
    if coeffs:
        C.plot_coefficients(host, st["coef"], coeffs, 0)
    j = run.index(host.get("ledger.agent", ""))
    publish_tables(host, run.tables(), run.plant_rows(j), run.arms[j].name, s.driving)
    host.set("arms.time", f"t = {run.tick * run.dt:.1f} s, tick {run.tick}, leg {len(run.legs)}")
    if host.mode != "headless" and host.frame_count % 4 == 0:
        size = C.raster_size(host, s.length[0])
        r = belief_rasters(host, cars, s)
        for name, img in C.raster_pictures(r, s, 0, size).items():
            host.publish_image(name, img)
    if charts and len(run) and (host.frame_count % CHART_EVERY == 0 or len(run) <= 2):
        publish_charts(host, run.charts(j, host.get("ledger.book", "dU")))


def draw_ghosts(host, st, arms, sizes, presets):
    """Each arm's ghost: the Humvee's model (or a box its size) in the arm's colour, see-through
    (``st["opacity"]``, one per arm, when given; else 0.55); a tag above it; and the goal's post.
    ``sizes`` are each arm's (length, width, wheelbase) (m), ``presets`` its vehicle preset (None on
    nav's bicycle, which has a Humvee's body). With ``st["cars"]`` False the world draws the arms'
    vehicles itself (a live run's), so only their tags are drawn."""
    for name in st["nodes"]:
        if host.scene.hasGraphics(name):
            host.scene.removeGraphics(name)
    st["nodes"], modeled = [], []
    for j, (a, (length, width, _), preset) in enumerate(zip(arms, sizes, presets, strict=True)):
        col = _arms.slot_rgb(a.slot)
        host.lab.add_mesh(f"arm{j}_tag", *_host.humvee_box(0.7, 0.7, 0.5), color=col)
        st["nodes"].append(f"arm{j}_tag")
        if not st.get("cars", True):  # the world's own vehicles
            modeled.append(True)
            continue
        model = _host.humvee_model(host, float(length)) if preset in (None, "humvee") else None
        name = f"arm{j}_car"
        if model is not None:
            model.add(host.scene, name, col)
        else:
            host.lab.add_mesh(name, *_host.humvee_box(float(length), float(width),
                                                      0.4 * float(length)), color=col)  # fmt: skip
        gn = host.scene.geometry_node(name)
        gn.setUseSingleColor(True)
        gn.setColor(*col)
        gn.setOpacity(float((st.get("opacity") or [0.55] * len(arms))[j]))
        st["nodes"].append(name)
        modeled.append(model is not None)
    u = float(max(sz[0] for sz in sizes))
    host.lab.add_mesh("arms_goal", *_host.humvee_box(0.16 * u, 0.16 * u, 2 * u),
                      color=(0.95, 0.80, 0.10))  # fmt: skip
    st["nodes"].append("arms_goal")
    st["modeled"] = modeled


def ghost_legend(arms, notes=None, opacity=None) -> dict:
    """The scene's legend, as the Stats window shows it (``arms.legend.*``): a line per colour
    slot in use (``slot<j>``), naming the arm whose cube, car and path are that colour (with its
    note from ``notes``, a name -> text dict, when it has one), and ``notes``: what stacked cubes
    and the yellow post mean. ``opacity`` is each arm's car's (``st["opacity"]``): a car under
    0.99 is see-through."""
    out = {f"slot{j}": "" for j in range(len(_arms.SLOT_NAMES))}
    for i, a in enumerate(arms):
        colour = _arms.SLOT_NAMES[a.slot % len(_arms.SLOT_NAMES)]
        note = (notes or {}).get(a.name, "")
        car = "solid" if opacity is not None and float(opacity[i]) >= 0.99 else "see-through"
        out[f"slot{a.slot % len(_arms.SLOT_NAMES)}"] = (
            f"{colour} cube: {a.name.strip()}{f' ({note})' if note else ''}\n"
            f"  {car} car, {colour} path"
        )
    out["notes"] = (
        "cubes stacked over one car: those runs are at the same spot\nyellow post: the goal"
    )
    return out


def update_ghosts(host, st, world, arms, poses, sizes, goal, follow, presets=None):
    """The ghosts at ``poses`` (each arm's rear axle x, y and heading), their tracks, the goal's
    post at ``goal``, and the camera on arm ``follow``. Live and replay both draw with it. With
    ``st["tracks"]`` None there are no running tracks (the scrubber draws each run's whole path).
    The legend (:func:`ghost_legend`, ``st["legend_notes"]`` its notes) is written when it
    changes."""
    import pycvc_gl
    from pycvc_gl.vehicle import seat_transform

    presets = presets if presets is not None else [None] * len(arms)
    sampler = None if world.height is None else world.z
    sized = [round(float(sz[0]), 3) for sz in sizes]
    if (
        st.get("modeled") is None
        or st.get("sized") != sized
        or (not all(st["modeled"]) and host.frame_count % 30 == 0
            and _host.humvee_model_path(host))  # fmt: skip
    ):  # a new plant's vehicles, or the model has come since
        draw_ghosts(host, st, arms, sizes, presets)
        st["sized"] = sized
    legend = ghost_legend(arms, st.get("legend_notes"), st.get("opacity"))
    if st.get("legend") != legend:
        host.set_many(legend, prefix="arms.legend")
        st["legend"] = legend
    centers = []
    for j, ((x, y, heading), (_, _, wheelbase)) in enumerate(zip(poses, sizes, strict=True)):
        h = 0.5 * float(wheelbase)
        cx, cy = float(x) + h * math.cos(heading), float(y) + h * math.sin(heading)
        centers.append((cx, cy))
        if host.scene.hasGraphics(f"arm{j}_car"):  # not where the world draws the vehicles
            host.scene.getGraphics(f"arm{j}_car").setTransform(
                seat_transform(cx, cy, float(heading), sampler)
            )
        host.scene.getGraphics(f"arm{j}_tag").setTransform(
            seat_transform(cx, cy, float(heading), sampler, lift=2.3 + 0.6 * j)
        )
        if st["tracks"] is not None and host.frame_count % 3 == 0:
            st["tracks"][j] = (st["tracks"][j] + [(float(x), float(y))])[-600:]
    gx, gy = goal
    host.scene.getGraphics("arms_goal").setTransform(
        [1, 0, 0, gx, 0, 1, 0, gy, 0, 0, 1, world.z(gx, gy), 0, 0, 0, 1]
    )
    if st["tracks"] is not None and host.frame_count % 6 == 0:
        for j, pts in enumerate(st["tracks"]):
            name = f"arm{j}_track"
            if host.scene.hasGraphics(name):
                host.scene.removeGraphics(name)
            if len(pts) >= 2:
                host.lab.add_path(name, [(x, y, world.z(x, y) + 0.3) for x, y in pts],
                                  _arms.slot_rgb(arms[j].slot))  # fmt: skip
                g = host.scene.geometry_node(name)
                g.setRenderMode(pycvc_gl.GeometryRenderMode_LINES)
                g.setLineWidth(2.5)
    cx, cy = centers[follow]
    mode = host.get("view.camera", "follow")
    if mode == "follow":
        if st["camera"] != "follow":
            u = float(max(sz[0] for sz in sizes))
            back, height = CHASE["city" if world.kind == "data" else "low"]
            host.set_many({"back": back * u, "height": height * u, "look_ahead": 1.5 * u,
                           "look_up": 0.4 * u, "cam_tau": 0.15, "pos_tau": 0.1},
                          prefix="viewers.main.camera.track")  # fmt: skip
        host.camera.setMode(pycvc_gl.CameraController.Mode_Track)
        host.camera.feedTrackTarget(cx, cy, world.z(cx, cy))
    elif st["camera"] != mode:  # once: the whole world, then the orbit is the viewer's
        mnx, mny, mxx, mxy = world.bounds
        host.camera.setMode(pycvc_gl.CameraController.Mode_Orbit)
        host.frame_bounds((mnx, mny, 0.0), (mxx, mxy, 40.0))
    st["camera"] = mode


if __name__ == "__main__":
    sys.exit(main())
