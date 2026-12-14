"""The Laboratory's acceptance tests (the engagement docs' Laboratory, §9), on live's arms.

- **Test 5:** one Retarget moves every arm's goal on the same tick, and the Stats rows tell
  apart the arms that drive apart.
- **Test 6, exact replay:** a session recorded with ``--record-trace`` (a Retarget pressed and a
  setting changed mid-run) replays with ``--replay-trace`` to byte-identical poses and the same
  final hash. The trace is the world's (libcvc's world traces, OW7j); libcvc's own replay of it
  waits on the world traces recording the nav scale.
- **Test 6, two policy builds:** replayed with another build of a policy, the run matches the
  recording until the first tick where the two builds' coefficients differ.

They run headless on the flat square (no download), each arm a vehicle of the document's world on
the kinematic plant, with arms that need no grl-snam-weights. They skip without pycvc_gl's Python
host and HostCars(scale=) (libcvc after 4.0.17); test 6 also needs libcvc's world traces.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from grl_snam.ariadne import _trace, live

#: bold's barrier weights are next to nothing: on the square it keeps nearer the walls than the
#: others, which drive alike there (tests/test_ariadne_live_arms.py).
ARMS = "untrained,constant,bold=const:1,0.01,0.01"
GOAL = "-20, -5"
#: The recorded session's frames, at 30 a second.
FRAMES = 450


def _ticks(frames: int) -> int:
    """The navigator's ticks in ``frames`` frames: one every ``pycvc_gl.cars.DT``, libcvc's tick
    (0.05 s before 4.0.2, then ``pycvc.SIM_TICK``: 0.06 s in 4.0.2, 7/120 s since)."""
    from grl_snam.ariadne import _cars

    return int(frames / 30.0 / _cars.C.DT + 1e-9)


def _ready() -> bool:
    from grl_snam.ariadne import _cars, _host

    return _host.HAS_HOST and _cars.HAS_CARS and not _cars.plant_why()


needs_host = pytest.mark.skipif(
    not _ready(),
    reason="needs pycvc_gl's Python host and pycvc_gl.cars' HostCars(scale=) (libcvc after 4.0.17)",
)
needs_trace = pytest.mark.skipif(not _trace.HAS_TRACE, reason=f"needs {_trace.INSTALL}")


def _main(args):
    from grl_snam.ariadne.__main__ import main

    return main(args)


def _run(args, actions=None):
    """``main(args)``, keeping the hosts it opens and running ``actions`` ({frame: fn(host)})
    before the port's own frame."""
    from grl_snam.ariadne import _host

    hosts = []
    real = _host.open_host

    def open_host(*a, **kw):
        host = real(*a, **kw)
        hosts.append(host)
        frames = [0]

        @host.on_frame
        def act(dt):
            frames[0] += 1
            if frames[0] in (actions or {}):
                actions[frames[0]](host)

        return host

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_host, "open_host", open_host)
        return _main(args), hosts


def _live(*extra):
    return ["live", "austin-freedrive", "--headless", "--world", "flat", "--plant", "kinematic",
            *extra]  # fmt: skip


def _log(path):
    from grl_snam.learning.runlog import RunLog

    return RunLog.load(path)


# ── Test 5 ─────────────────────────────────────────────────────────────────────────────────────


@needs_host
def test_5_one_retarget_moves_every_arm_and_the_stats_tell_them_apart(tmp_path):
    pytest.importorskip("torch")
    code, hosts = _run(
        _live("--frames", "450", "--arms", ARMS, "--set", f"arms.goal={GOAL}",
              "--log", str(tmp_path / "run.npz")),
        {120: lambda h: h.emit("arms_retarget")},
    )  # fmt: skip
    assert code == 0
    a = _log(tmp_path / "run.npz").arrays
    tick = int(a["leg_tick"][1])
    for j in range(3):
        moved = np.flatnonzero(a["goal_x"][:, j] != a["goal_x"][0, j])
        assert moved[0] == tick
    rows = hosts[0].get_tree("arms.stats")
    shown = [(r["clear_mean"], r["path"], r["elapsed"]) for r in rows]
    assert shown[2] not in shown[:2], shown  # bold drives its own way


# ── Test 6 ─────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """A recorded session: three arms, the Retarget pressed at frame 120, the top speed set to
    6 m/s at frame 200 (a slider's write)."""
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("lab")
    code, _ = _run(
        _live("--frames", str(FRAMES), "--arms", ARMS, "--seed", "3", "--set", f"arms.goal={GOAL}",
              "--record-trace", str(root / "s.trace"), "--log", str(root / "rec.npz")),
        {120: lambda h: h.emit("arms_retarget"), 200: lambda h: h.set("nav.vehicle.vmax", "6")},
    )  # fmt: skip
    return dict(root=root, code=code)


@needs_host
@needs_trace
def test_6_the_trace_holds_the_sessions_inputs(session):
    import pycvc

    assert session["code"] == 0
    t = pycvc.input_trace.read(str(session["root"] / "s.trace"))
    header = json.loads(t.header.to_json())
    start = int(header.get("start_tick", 0))
    recs = [t.records[k] for k in range(t.record_count())]
    first = [r.name for r in recs if r.kind_name() == "event" and r.tick == start]
    later = [(r.tick, r.name) for r in recs if r.kind_name() == "event" and r.tick > start]
    # On its first tick the world writes its navigators' keys under the port's prefix, each once,
    # as they first read them: the trace keeps them (a write to a watched key), and a replay's
    # world writes the same. The session's own writes are the rest.
    tick1 = start + live.quanta()
    seeded = [r.path for r in recs if r.kind_name() == "set" and r.tick == tick1]
    assert seeded and len(set(seeded)) == len(seeded)
    assert all(k.startswith("live.nav.") for k in seeded)
    sets = [r.path for r in recs if r.kind_name() == "set" and r.tick > start and r.tick != tick1]
    assert first.count("world.spawn") == 3  # the arms, each a vehicle of the world
    assert [n for _, n in later] == ["entity.goal"] * 3  # the Retarget: every arm's, one tick
    assert len({k for k, _ in later}) == 1
    assert sets == ["live.nav.vehicle.vmax"] or sets == ["nav.vehicle.vmax"], sets
    assert t.end.present and t.end.hash.startswith("sha256:")
    meta = header["meta"] if isinstance(header["meta"], dict) else json.loads(header["meta"])
    assert [a["name"] for a in meta["arms"]] == ["untrained", "constant", "bold"]
    assert meta["seed"] == 3 and meta["plant"] == "kinematic"
    assert meta["scale"] == pytest.approx(1.0 / 300.0)  # which the world trace leaves out


@needs_host
@needs_trace
def test_6_exact_replay(session, capsys):
    """The replay gives byte-identical poses and the same final hash."""
    root = session["root"]
    capsys.readouterr()
    code, hosts = _run(_live("--replay-trace", str(root / "s.trace"),
                             "--log", str(root / "rep.npz")))  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "the replay matches the trace" in out, out
    rec, rep = _log(root / "rec.npz").arrays, _log(root / "rep.npz").arrays
    n = len(rec["t"])
    assert len(rep["t"]) == n >= _ticks(FRAMES) - 1  # every frame's ticks, recorded and replayed
    for k in ("x", "y", "heading", "speed", "goal_x", "goal_y", "tel_alpha", "book_context"):
        assert rec[k].tobytes() == rep[k].tobytes(), k
    assert rec["leg_tick"].tolist() == rep["leg_tick"].tolist()
    assert "all matched" in hosts[0].get("trace.status")


@needs_host
@needs_trace
@pytest.mark.xfail(reason="a world trace does not record WorldEntities.set_nav_scale yet: libcvc's "
                          "own replay plans at the world's default scale, the arms at 1/300")  # fmt: skip
def test_6_a_one_arm_trace_replays_in_libcvc(tmp_path):
    """A one-arm session's trace is the world's: libcvc's own headless replay
    (``pycvc.world_trace_replay``, cvc trace verify's) matches it, the Retarget included."""
    import pycvc

    pytest.importorskip("torch")
    path = tmp_path / "one.trace"
    code, _ = _run(_live("--frames", "300", "--arms", "untrained", "--set", f"arms.goal={GOAL}",
                         "--record-trace", str(path)),
                   {90: lambda h: h.emit("arms_retarget")})  # fmt: skip
    assert code == 0
    r = pycvc.world_trace_replay(pycvc.make_app(), pycvc.input_trace.read(str(path)))
    assert r["matched"] and r["compared"] > 100, r["report"]


@needs_host
@needs_trace
def test_6_seeking_back_runs_again_from_tick_0(session):
    """A seek plays the trace's ticks to the play head, a tick a frame; a seek back loads the
    document again (the world's entities are numbered from 1 again) and runs from tick 0. Forward
    or back, the replay is the recording at that tick, and it still matches to the end."""
    root = session["root"]
    rec = _log(root / "rec.npz").arrays
    seen = {}
    plan = [("0.6", "ahead"), ("0.2", "back"), ("1", "end")]
    at = {"step": 0, "asked": False}

    def act(h):  # each seek once the last is there: trace.status's tick, the first at its target
        if at["step"] >= len(plan):
            return
        pos, name = plan[at["step"]]
        status = h.get("trace.status") or ""
        if not at["asked"]:
            if status:  # the replay has its play head: a drag from here on is a seek
                h.set("play.pos", pos)
                at["asked"] = True
            return
        tick, _, rest = status.removeprefix("tick ").partition(" of ")
        # A tick is live.quanta() of the clock's: the play head lands on the first at or past it.
        if rest and 0 <= int(tick) - round(float(pos) * int(rest.split(",")[0])) < live.quanta():
            seen[name] = (status, h.get_tree("arms.stats"))
            at.update(step=at["step"] + 1, asked=False)

    code, hosts = _run(
        _live("--replay-trace", str(root / "s.trace"), "--set", "view.paused=1", "--frames",
              "700", "--log", str(root / "seek.npz")),
        dict.fromkeys(range(2, 700), act),
    )  # fmt: skip
    assert code == 0 and set(seen) == {"ahead", "back", "end"}, seen
    assert "all matched" in seen["ahead"][0] and "all matched" in seen["end"][0]
    seek = _log(root / "seek.npz").arrays  # the last pass: from tick 0 (the seek back) to the end
    n = len(rec["t"])
    assert len(seek["t"]) == n
    assert seek["x"].tobytes() == rec["x"].tobytes()


def _gated_nets(tmp_path):
    """Two builds of one policy: a seeded CoefMLP with one hidden unit gated on the distance to the
    goal (the unit is exactly 0 until the goal is near: SiLU of a large negative number), passed
    on alone by one unit of the next layer, whose weights to the coefficients are 0 in the first
    build and pull beta and gamma down in the second. Until the gate opens they are bit for bit the
    same net; once it is open the second build's barrier falls to next to nothing, which a Humvee's
    drive shows at once (an arm whose barrier is 2 or more drives as another on open ground: the
    plant's accel limit binds)."""
    torch = pytest.importorskip("torch")
    import grl_snam.sdf_nav as sdf_nav
    from grl_snam.tools.coef_export import write_coef_mlp

    torch.manual_seed(7)
    net = sdf_nav.CoefMLP()
    with torch.no_grad():
        first = net.net[0]
        first.weight[0].zero_()
        first.weight[0, 1] = -2000.0  # feature 1: the distance to the goal (normalized)
        # Open below 0.37 (111 m at 1/300): the arm starts 120 m out and gets there about 50 ticks
        # in. (Its navigator's carrot leaves the goal about 110 ticks in, the world's tracked drive
        # taking a Humvee at 1/300 for stalled, so a gate nearer the goal never opens.)
        first.bias[0] = 2000.0 * 0.41 - 100.0
        relay = net.net[2]  # its unit 0 is the gate's alone
        relay.weight[0].zero_()
        relay.weight[0, 0] = 1.0
        relay.bias[0] = 0.0
        net.net[4].weight[:, 0] = 0.0
    write_coef_mlp(net, str(tmp_path / "a.cvcnav"))
    with torch.no_grad():
        net.net[4].weight[1:3, 0] = -5.0  # beta, gamma
    write_coef_mlp(net, str(tmp_path / "b.cvcnav"))
    return tmp_path / "a.cvcnav", tmp_path / "b.cvcnav"


@needs_host
@needs_trace
def test_6_two_policy_builds(tmp_path, capsys):
    """Replayed with the other build, the run is the recording's, byte for byte, until the first
    tick where the two builds' coefficients differ; after it, the trajectory departs."""
    a, b = _gated_nets(tmp_path)
    code, _ = _run(_live("--frames", "450", "--arms", f"gated={a}", "--record-trace",
                         str(tmp_path / "g.trace"), "--log", str(tmp_path / "a.npz")))  # fmt: skip
    assert code == 0
    capsys.readouterr()
    code, _ = _run(_live("--replay-trace", str(tmp_path / "g.trace"), "--arms", f"gated={b}",
                         "--log", str(tmp_path / "b.npz")))  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "departs from the trace at tick" in out, out
    ra, rb = _log(tmp_path / "a.npz").arrays, _log(tmp_path / "b.npz").arrays
    coef = np.stack([ra["tel_alpha"][:, 0] != rb["tel_alpha"][:, 0],
                     ra["tel_beta"][:, 0] != rb["tel_beta"][:, 0],
                     ra["tel_gamma"][:, 0] != rb["tel_gamma"][:, 0]]).any(axis=0)  # fmt: skip
    k0 = int(np.argmax(coef))
    assert coef.any() and k0 > 20, k0  # the gate holds the builds alike for a while
    for f in ("x", "y", "heading", "speed"):
        assert ra[f][:k0].tobytes() == rb[f][:k0].tobytes(), f
    assert not np.array_equal(ra["x"][k0:], rb["x"][k0:])


# ── refusals ───────────────────────────────────────────────────────────────────────────────────


@needs_host
def test_traces_refusals(tmp_path, capsys):
    if not _trace.HAS_TRACE:
        assert _main(_live("--record-trace", str(tmp_path / "x.trace"))) == 2
        assert "traces need" in capsys.readouterr().err
        return
    assert _main(["live", "austin-freedrive", "--headless", "--world", "flat",
                  "--record-trace", str(tmp_path / "x.trace")]) == 2  # the torch path  # fmt: skip
    assert _main(_live("--record-trace", "a", "--replay-trace", "b")) == 2
    (tmp_path / "bad.trace").write_text("not a trace\n")
    assert _main(_live("--replay-trace", str(tmp_path / "bad.trace"))) == 2
    err = capsys.readouterr().err
    assert "module-level" in err and "not both" in err and "bad.trace" in err


def test_the_hash_is_the_worlds():
    """The trace's hash is the world's own state hash (its physics and every entity's pose, goal,
    command and intent): one hash over every arm, as libcvc's replay computes it."""

    class _Runtime:
        @staticmethod
        def world_state_hash():
            return "sha256:aa"

    class _Host:
        runtime = _Runtime()

    assert _trace.state_hash(_Host()) == "sha256:aa"


def test_tracing_is_documented_where_it_is_refused():
    """The torch path's refusal and the trace flags say what they need."""
    from grl_snam.ariadne import live

    assert "module-level" in live.TORCH_ARMS
    assert "input_trace_recorder" in _trace.INSTALL
