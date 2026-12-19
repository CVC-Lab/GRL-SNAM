"""Demo 2c's baselines (grl_snam.coph.baselines): the numpy world against CoPH's, the shield, the
classical planners, the multi-agent environment and its API, the agents' memory, and a few
iterations of MAPPO and CommNet. Needs torch (CoPH's world and the policies), not pycvc_gl."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from grl_snam.coph import coverage_demo as C  # noqa: E402
from grl_snam.coph.baselines import classical as K  # noqa: E402
from grl_snam.coph.baselines import env as E  # noqa: E402
from grl_snam.coph.baselines import ladder as BL  # noqa: E402
from grl_snam.coph.baselines import mappo as M  # noqa: E402
from grl_snam.coph.baselines import plant as P  # noqa: E402
from grl_snam.coph.floor import LADDER  # noqa: E402
from grl_snam.coph.maze_geometry import CORRIDOR_RADIUS, distance_to_network  # noqa: E402
from grl_snam.coph.shapes import slab_sweep  # noqa: E402

SEED = 81000


# ── the world ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", LADDER)
def test_the_plant_steps_and_hits_as_coph_s_floor_world(name):
    """The same state, force and hit as ``FloorWorld.step`` for random steps across the floor,
    near walls and past the corridor's edge included."""
    spec = C.specification(SEED, floor=name)
    world = C.FloorWorld(
        dict(spec, initial=spec["initials"][0], goal=spec["goals"][0], risk_weight=0.25),
        C.configuration(spec["steps"]),
    )
    f = P.floor(name)
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(400):
        x = np.array([rng.uniform(-0.8, 7.8), rng.uniform(-0.8, 5.8), *rng.normal(0, 0.4, 2)])
        u = rng.normal(0, 1.5, 2)
        y, hit, _, _ = world.step(x, u)
        assert np.allclose(P.flow(x, u), y, rtol=0, atol=1e-13)
        assert bool(f.hits(x[None, :2], y[None, :2])[0]) == hit
        hits += hit
    assert 0 < hits < 400  # both kinds of step were tried


@pytest.mark.parametrize("name", ["open", "islands", "aisles"])
def test_the_lane_distance_is_exact_within_the_corridor(name):
    f = P.floor(name)
    spec = C.specification(SEED, floor=name)
    rng = np.random.default_rng(3)
    p = rng.uniform([-2.0, -2.0], [9.0, 7.0], (4000, 2))
    want = distance_to_network(p, spec["network_nodes"], spec["network_edges"])
    got = f.network_distance(p)
    inside = want <= CORRIDOR_RADIUS
    assert np.allclose(got[inside], want[inside], rtol=0, atol=1e-12)
    assert np.all(got[~inside] > CORRIDOR_RADIUS)


@pytest.mark.parametrize("name", ["rooms", "aisles", "island"])
def test_the_wall_sweep_is_the_slabs(name):
    f = P.floor(name)
    spec = C.specification(SEED, floor=name)
    rng = np.random.default_rng(5)
    a = rng.uniform(-0.5, 7.5, (300, 2))
    b = a + rng.normal(0, 0.6, (300, 2))
    got = f.wall_sweep(a, b)
    for k in range(len(a)):
        want = min(slab_sweep(a[k], b[k], o) for o in spec["obstacles"])
        assert got[k] == pytest.approx(want, abs=1e-12)


def test_the_shield_keeps_head_on_robots_apart():
    ep = P.Episodes("open", [SEED, SEED + 1], record=True)
    ep.x[:, 0] = [2.0, 2.0, 0.0, 0.0]
    ep.x[:, 1] = [5.0, 2.0, 0.0, 0.0]
    closest = math.inf
    for _ in range(150):
        cmd = np.zeros((2, 2, 2))
        cmd[:, 0] = [P.CRUISE, 0.0]
        cmd[:, 1] = [-P.CRUISE, 0.0]
        ep.advance(cmd)
        closest = min(closest, float(np.linalg.norm(ep.x[0, 0, :2] - ep.x[0, 1, :2])))
    assert ep.outcome == [None, None]
    assert P.CONTACT < closest < 1.0
    assert np.abs(ep.x[0, :, 2:4]).max() < 0.01  # both held still, face to face
    m = ep.record(0, "test")["metrics"]
    assert m["avoiding"][0] > 0 and m["avoiding"][1] > 0  # the shield held each for the other


def test_the_shield_stops_a_robot_at_a_wall_and_lets_it_back_off():
    ep = P.Episodes("rooms", [SEED])
    ep.x[0, 0] = [3.0, 1.0, 0.0, 0.0]  # the west room, 0.5 m from the wall at x = 3.5
    ep.x[0, 1] = [7.0, 5.0, 0.0, 0.0]
    for _ in range(60):
        ep.advance(np.array([[[P.CRUISE, 0.0], [0.0, 0.0]]]))
    assert ep.outcome == [None] and ep.shielded[0, 0] == 2
    assert P.floor("rooms").wall_distance(ep.x[0, 0, :2]) > P.HIT
    stuck = ep.x[0, 0, 0]
    for _ in range(10):
        ep.advance(np.array([[[-P.CRUISE, 0.0], [0.0, 0.0]]]))
    assert ep.x[0, 0, 0] < stuck - 0.1


def test_the_shield_slides_a_robot_along_a_wall():
    """Driven slantwise into an aisle's wall from 3 cm inside the shield's margin, a robot slides
    along the wall instead of stopping (straight into it, it stops: the test above)."""
    f = P.floor("aisles")
    ep = P.Episodes("aisles", [SEED])
    ep.x[0, 0] = [4.0, 2.30, 0.0, 0.0]  # the wall at y = 2.5 is 0.15 m off; 0.03 m of room
    ep.x[0, 1] = [7.0, 5.0, 0.0, 0.0]
    assert f.clearance(ep.x[0, 0, :2]) < P.SHIELD
    slant = P.CRUISE / math.sqrt(2)
    for _ in range(20):
        ep.advance(np.array([[[slant, slant], [0.0, 0.0]]]))
        assert ep.shielded[0, 0] == 1
    assert ep.outcome == [None]
    assert ep.x[0, 0, 0] > 4.3 and f.wall_distance(ep.x[0, 0, :2]) > P.HIT


def test_random_driving_never_reaches_the_corridor_s_edge():
    """Compass directions held for 3 s, as an untrained policy drives: the shield keeps every
    robot out of the world's hit margin, with room for the hit test's padding (half a step at
    cruise). At the old 0.04 m margin one of these 16 episodes hit the edge."""
    vec = E.VectorCoverage("open", batch=16, seeds=list(range(5000, 5016)))
    rng = np.random.default_rng(1)
    lowest = math.inf
    for k in range(300):
        if k % 6 == 0:
            act = rng.integers(1, len(E.ACTIONS), (16, 2))
        vec.step(act)
        lowest = min(lowest, float(vec.ep.f.clearance(vec.ep.x[..., :2]).min()))
    assert not any(s["outcome"] == "wall" for s in vec.finished)
    assert lowest > P.CRUISE * P.DT / 2


def test_an_episode_is_measured_by_coph_s_metrics():
    ep = P.Episodes("island", [SEED], steps=30, record=True)
    while ep.outcome[0] is None:
        ep.advance(np.array([[[P.CRUISE, 0.0], [0.0, -P.CRUISE]]]))
    r = ep.record(0, "test", bytes_sent=[dict(coverage=10), dict(coverage=5)])
    m = r["metrics"]
    assert m["outcome"] == "timeout" and m["end"] == pytest.approx(30 * P.DT)
    assert m["floor"] == "island" and 0 < m["covered"] < 0.2
    assert m["bytes_coverage"] == 15 and m["bytes_field"] == 0
    assert m["updates_judged"] == [0, 0]
    json.dumps(C._finite(r), allow_nan=False)


def test_readings_are_the_world_s_sensing():
    """The same 13 points and noise as ``World.sense`` for the same robot and step."""
    spec = C.specification(SEED)
    world = C.FloorWorld(
        dict(spec, initial=spec["initials"][1], goal=spec["goals"][1], risk_weight=6.0),
        C.configuration(spec["steps"]),
    )
    world.seed = SEED * 2 + 1
    ep = P.Episodes("open", [SEED])
    ep.tick[0] = 500  # 60 s: every spill is out
    world.time = 60.0
    x = np.array([4.0, 3.0, 0.0, 0.0])
    ep.x[0, 1] = x
    points, values = ep.readings(0, 1)
    obs = world.sense(x, 500)
    assert np.allclose(points, [r.q for r in obs.readings])
    assert np.allclose(values, [r.value for r in obs.readings], rtol=0, atol=1e-12)


# ── the classical planners ─────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def classical_open():
    return {arm: K.episode(SEED, arm, "open") for arm in K.ARMS}


def test_both_classical_arms_finish_the_open_floor(classical_open):
    for arm, r in classical_open.items():
        m = r["metrics"]
        assert m["outcome"] == "done", arm
        assert m["spills_cleaned"] == 3 and m["contacts"] == 0 and m["collisions"] == 0
        assert m["closest"] > P.CONTACT
    off, shared = (classical_open[a]["metrics"] for a in ("frontier", "auction"))
    assert off["bytes_coverage"] == 0 and shared["bytes_coverage"] > 0
    assert shared["time_to_cover"] < off["time_to_cover"]  # sharing coverage helps, as in CoPH


def test_auction_messages_are_counted_as_sent(classical_open):
    r = classical_open["auction"]
    m = r["metrics"]
    sends = math.floor(m["end"] / (P.DT * P.UPDATE_EVERY)) + 1
    each = [a["bytes"]["coverage"] for a in r["agents"]]
    assert all(sends * 60 < b < sends * 2000 for b in each)  # at least the header each time


def test_a_node_dries_only_on_a_reading_near_it():
    """A dry reading at the far edge of node (5, 1)'s cell (from the next aisle, through the
    wall) leaves it wet; a dry reading at the node dries it; a wet reading anywhere in the cell
    wets it."""
    f = P.floor("aisles")
    node = int(f.nearest(np.array([5.0, 1.0])))
    edge = np.array([[5.0, 1.45]])  # still nearest (5, 1), 0.45 m from it
    memory = P.WetMemory(f)
    memory.sense(edge, np.array([0.5]), 0.0)
    assert node in memory.wet
    memory.sense(edge, np.array([0.01]), 1.0)
    assert node in memory.wet
    memory.sense(np.array([[5.0, 1.1]]), np.array([0.01]), 2.0)
    assert node not in memory.wet and memory.dried[node] == 2.0


def test_the_cleaner_leaves_a_spill_patch_it_has_tried():
    """Wet at (6, 1), whose node it has reached and found still wet, and at (6, 2) across the
    wall: the cleaner goes to (6, 2), and tries (6, 1) again only after it has dried."""
    f = P.floor("aisles")
    spec = C.specification(SEED, floor="aisles")
    cleaner = K.Robot(f, spec, spec["cleaner"], False)
    near, far = (int(f.nearest(np.array(p))) for p in ([6.0, 1.0], [6.0, 2.0]))
    for n in (near, far):
        cleaner.memory.mark_wet(n, 0.0, 0.5, "sensed")
    assert sorted(cleaner.spill_targets()) == sorted([near, far])
    cleaner.tried[near] = cleaner.memory.wet[near]["first"]
    assert cleaner.spill_targets() == [far]
    cleaner.memory.mark_dry(near, 1.0, "sensed")
    cleaner.memory.mark_wet(near, 2.0, 0.5, "sensed")
    assert sorted(cleaner.spill_targets()) == sorted([near, far])


@pytest.mark.parametrize(
    "name, seed, why",
    [
        # Circling the other robot did not count as held up, and a robot giving way that was
        # held up itself never handed over: the cleaner stood still for 260 s.
        ("island", 81001, "circling"),
        # A spill node at a spill's edge turned wet and dry as the avoider moved, and with
        # coverage messages the cleaner turned back every 4 s.
        ("island", 81009, "flicker"),
        # Head to head in an aisle, the line of travel tilted out of the aisle and both robots
        # gave way inside it; then the cleaner, pushed round a wall's end, drove into the wall.
        ("aisles", 81002, "aisle"),
    ],
)
def test_classical_standoffs_found_in_the_pilots_clear(name, seed, why):
    m = K.episode(seed, "auction", name)["metrics"]
    assert m["outcome"] == "done" and m["spills_cleaned"] == 3, why
    assert m["contacts"] == 0 and m["collisions"] == 0


def test_a_classical_robot_gives_way_in_an_aisle():
    """Two robots meeting in a 1 m aisle cannot pass: one backs out to the hall."""
    f = P.floor("aisles")
    spec = C.specification(SEED, floor="aisles")
    robots = [K.Robot(f, spec, i, False) for i in range(2)]
    cleaner, avoider = np.array([2.0, 2.0, 0.3, 0.0]), np.array([3.0, 2.0, 0.0, 0.0])
    assert robots[1].give_way(avoider[:2], cleaner, 0.0) is False  # deeper in, no way out
    assert robots[0].give_way(cleaner[:2], avoider, 0.0) is True
    node = f.nodes[robots[0].goal]
    assert node[0] <= 1.0  # in the hall
    assert robots[0].mode == "give way"


# ── the environment ────────────────────────────────────────────────────────────────────────────


def test_the_parallel_env_has_pettingzoo_s_api():
    env = E.CoverageParallelEnv("islands", steps=40)
    obs, infos = env.reset(seed=SEED)
    assert env.agents == list(E.AGENTS) == env.possible_agents
    assert set(obs) == set(infos) == set(E.AGENTS)
    for a in E.AGENTS:
        assert env.observation_space(a).contains(obs[a].clip(-1e6, 1e6))
        assert obs[a].shape == (E.OBS,) and env.action_space(a).n == len(E.ACTIONS)
    assert env.state().shape == (len(E.STATE) * E.GRID[0] * E.GRID[1] + 5,)
    rng = np.random.default_rng(1)
    steps = 0
    while env.agents:
        acts = {a: env.action_space(a).sample(rng) for a in env.agents}
        obs, rew, term, trunc, infos = env.step(acts)
        steps += 1
        assert rew["cleaner"] == rew["avoider"]  # the team's reward
    assert steps == math.ceil(40 / E.REPEAT)
    assert trunc == {"cleaner": True, "avoider": True} and not any(term.values())
    assert infos["cleaner"]["outcome"] == "timeout"
    assert infos["cleaner"]["metrics"]["floor"] == "islands"
    with pytest.raises(RuntimeError):
        env.step({a: 0 for a in E.AGENTS})


def test_observations_are_local():
    vec = E.VectorCoverage("open", seeds=[SEED, SEED], auto_reset=False)
    vec.ep.x[0] = [[1.0, 1.0, 0, 0], [6.0, 4.0, 0, 0]]  # far apart
    vec.ep.x[1] = [[1.0, 1.0, 0, 0], [1.8, 1.0, 0, 0]]  # within sensor range
    vec.rng = np.random.default_rng(0)  # the readings' noise, the same for both looks
    obs = vec.observe()
    other = slice(E.OBS - E.OTHER, E.OBS)
    patch = obs[..., E.OWN : E.OWN + len(E.CHANNELS) * E.PATCH**2].reshape(2, 2, 5, -1)
    assert not obs[0, :, other].any() and not patch[0, :, 4].any()
    assert obs[1, 0, other][4] == 1 and obs[1, 0, other][0] == pytest.approx(0.8 / P.SENSOR)
    assert patch[1, 0, 4].sum() == 1
    vec.ep.first[0, 1] = 0.0  # the other robot's coverage is not observed
    vec.rng = np.random.default_rng(0)
    assert np.array_equal(vec.observe()[0, 0], obs[0, 0])


def test_the_memory_holds_only_what_the_robot_observed():
    vec = E.VectorCoverage("open", seeds=[SEED], auto_reset=False)
    mem = E.Memory("open", 1)
    obs = vec.reset()
    mem.update(obs, vec.ep.time)
    for _ in range(20):
        obs, _, _ = vec.step(np.array([[1, 3]]))  # east, and north
        mem.update(obs, vec.ep.time)
    maps = mem.maps(obs)
    own = np.isfinite(vec.ep.first[0, 0])
    swept = maps[0, 0, 1].ravel() > 0
    assert swept.sum() > 0 and np.all(own[swept])  # it swept nothing it did not cover
    assert not np.any(maps[0, 0, 1].ravel()[~own & np.isfinite(vec.ep.first[0, 1])])
    assert maps[0, 0, 3].sum() == 1 and maps[0, 0, 4].sum() == 0


def test_spent_episodes_restart_with_fresh_seeds():
    vec = E.VectorCoverage("open", batch=2, steps=8, first_seed=5)
    vec.reset()
    for _ in range(3):
        _, reward, ended = vec.step(np.zeros((2, 2), int))
    assert [f["seed"] for f in vec.finished] == [5, 6]
    assert vec.ep.seeds == [7, 8] and vec.ep.running.all()
    assert all(f["outcome"] == "timeout" for f in vec.finished)


# ── MAPPO and CommNet ──────────────────────────────────────────────────────────────────────────


def test_commnet_messages_flow_between_the_robots():
    actor = M.Actor(message=4)
    obs = torch.zeros(3, 2, E.OBS)
    maps = torch.zeros(3, 2, len(E.MAP), *E.GRID)
    maps.requires_grad_(False)
    obs2 = obs.clone()
    obs2[:, 1, 0] = 1.0  # only the avoider's observation differs
    a, said = actor(obs, maps)
    b, _ = actor(obs2, maps)
    assert said.shape == (3, 2, 4)
    assert not torch.allclose(a[:, 0], b[:, 0])  # the cleaner heard the difference
    plain = M.Actor(message=0)
    a, said = plain(obs, maps)
    b, _ = plain(obs2, maps)
    assert said is None and torch.allclose(a[:, 0], b[:, 0])


def test_mappo_trains_evaluates_and_resumes(tmp_path):
    kw = dict(batch=2, horizon=4, steps=16, eval_seeds=(SEED,), threads=1, eval_every=2)
    curve = M.train(tmp_path, "open", message=4, iterations=2, **kw)
    assert [r["kind"] for r in curve] == ["eval", "train", "train", "eval"]
    assert curve[0]["iteration"] == 0 and curve[0]["decisions"] == 0  # the untrained policy
    ev = [r for r in curve if r["kind"] == "eval"][-1]
    assert ev["decisions"] == 2 * 2 * 4 and ev["n"] == 1
    final = json.loads((tmp_path / "final.json").read_text())
    m = final["metrics"][0]
    assert m["bytes_coverage"] == 2 * 4 * M.FLOAT_BYTES * math.ceil(16 / E.REPEAT)
    more = M.train(tmp_path, "open", message=4, iterations=3, **kw)
    assert more[-1]["iteration"] == 3 and more[-1]["decisions"] == 3 * 2 * 4
    assert sum(r["iteration"] == 0 for r in more) == 1  # a resume does not evaluate it again


def test_evaluating_the_untrained_policy_leaves_training_s_random_state():
    torch.manual_seed(0)
    actor = M.Actor(4)
    before = torch.get_rng_state()
    row = M.untrained(actor, "open", (SEED,), "commnet4", steps=16)
    assert torch.equal(torch.get_rng_state(), before)
    assert row["kind"] == "eval" and row["iteration"] == 0 and row["n"] == 1


def test_the_ladder_reports_the_baselines_beside_coph(tmp_path):
    policy = tmp_path / "mappo"
    kw = dict(batch=2, horizon=4, steps=30, eval_seeds=(SEED,), threads=1, eval_every=1)
    M.train(policy, "island", iterations=2, **kw)
    report = tmp_path / "report"
    out = BL.main(
        [
            "--out", str(report), "--floors", "island", "--seeds", str(SEED),
            "--steps", "30", "--workers", "1", "--learned", str(policy),
        ]
    )  # fmt: skip
    floor = out["floors"]["island"]
    assert set(floor["arms"]) == set(K.ARMS) | {"mappo"}
    assert floor["arms"]["frontier"]["outcomes"]["timeout"] == 1
    assert "coverage" in floor["coph"]  # the published ladder's arms
    assert out["coph_source"] == "docs/coph-ladder/ladder.json"  # no local paths
    text = (report / "BASELINES.md").read_text(encoding="utf-8")
    assert "| island | CoPH coverage |" in text and "| island | auction | 0/1 |" in text
    assert "| island | mappo | 0/1 |" in text
    assert "auction - frontier" in floor["paired"]
    assert {"mappo - frontier", "mappo - auction"} <= set(floor["paired"])
    assert "| island | mappo - frontier | 1 | 0 | - |" in text and "by 120 s (points)" in text
    svg = (report / "curves" / "island-mappo-covered_60.svg").read_text(encoding="utf-8")
    assert svg.count("<circle") == 3 and "CoPH coverage" in svg and "auction" in svg
    assert "training episodes" in svg
    assert len(list((report / "curves").glob("island-mappo-*.svg"))) == len(BL.CURVES)

    # Paired with a CoPH run by seed: here the frontier episode stands in for CoPH's `off`, so
    # the pair differs by nothing. Arms no pair needs are not read (this one is not a record).
    from grl_snam.coph.evaluation import load

    coph = tmp_path / "coph" / "island" / "episodes"
    coph.mkdir(parents=True)
    r = load(report / "island" / "episodes" / f"{SEED}_frontier.json.gz")
    r["metrics"]["arm"] = "off"
    C._dump_gz(coph / f"{SEED}_off.json.gz", r)
    (coph / f"{SEED}_coverage_field.json.gz").write_bytes(b"not a record")
    out = BL.summarize(
        report, ["island"], K.ARMS, coph_episodes=tmp_path / "coph", learned_dirs=[policy]
    )
    paired = out["floors"]["island"]["paired"]
    pair = paired["frontier - CoPH off"]
    assert pair["n"] == 1 and pair["stats"]["covered_60"]["mean"] == 0.0
    assert "auction - CoPH coverage" not in paired
    # The trained policy pairs with CoPH's arms too: against the stand-in, as against the frontier.
    assert paired["mappo - CoPH off"]["n"] == 1
    for k in ("covered_60", "covered_120"):
        assert (
            paired["mappo - CoPH off"]["stats"][k]["mean"]
            == paired["mappo - frontier"]["stats"][k]["mean"]
        )
    assert "mappo - CoPH coverage" not in paired
