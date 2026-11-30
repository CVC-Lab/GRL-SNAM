"""Live parity: the vendored torch CoPH crossing against libcvc's native fleet.

libcvc's C++ twin of ``grl_snam.coph`` (``cvc/nav/coph_*.h``) is pinned to GRL-SNAM's golden
(``tests/fixtures/coph_golden``, written by ``grl_snam.tools.coph_golden``), which libcvc's C++
tests read. G12, the golden's episode, stops after 60 ticks. This test is C6's "live parity" item
(libcvc ``docs/roadmap/NAV-COPH-ROADMAP.md`` §4.6): it runs the whole crossing both ways, side by
side, and compares them at run time:

- torch: the demos' runner (``staggered_demo.execute``, arm ``reciprocal_fixed``), the code
  behind ``grl-snam coph`` and G12, with two ``CrossingLearner`` agents on G12's world;
- native: ``pycvc.NavCophFleet.run_crossing`` on the same world, as libcvc's
  ``CophFleet.TheEnergyAccountStaysAtRoundOffOverALongRun`` and ``test_pycvc_nav_coph.py`` run it.

The same world, seeds and noise:

- the crossing's doors, damping, starts and goals are ``crossing_demo.specification``'s;
- the world seeds are G12's (152000 and 152001, the readings' uid prefixes);
- the sensor noise is G12's fixed rational pattern (``coph_golden_episode.noise``), so both sides
  sense the same readings at their own positions;
- the configuration is the demos' profile with ``steps`` = 2000, and the communication is G12's
  (byte budget 4e6, ttl 300). A quick test checks that the two sides agree on every field.

**The bootstrap draws.** An export resamples its update batches twice (CooperativeLearner's
bootstrap, then TerrainLearner's), with 8 members of as many block indices as there are blocks.
The torch learners seed numpy generators for this; the native fleet draws from its own
``std::mt19937`` (``coph_fleet_config.seed``) through ``detail::pick_below``, the same numbers on
every standard library (D8). ``NavCophFleet`` takes no draw source, so the torch side takes the
fleet's: ``FleetDraws`` is ``std::mt19937`` (Python's own Mersenne Twister, seeded as the C++
seeds it) with ``pick_below`` written out, and ``ParityLearner`` hands its numbers to the
learners' generators in the order ``coph_export`` draws them. At an export with any blocks, that
is both bootstraps at once, even when the export then makes no packet and the second bootstrap is
never fitted, as the C++ does. In this world the draws reach nothing the fleet reports: a torch run
with other draws (seed 8) matched the native one as closely, decision for decision, since the
draws only shape the packets' covariances and the crossing's risk is flat. They are mirrored so
the two sides send the same packets, and so the comparison stays exact in a world where they
matter.

**What is compared, and at which tier.**

- Decisions, bit for bit, as G12 has them: per agent the step at which it reaches its goal, its
  outcome, every boundary's stage, version and done, every routed control's reasons, route nodes,
  waypoint, guard steps and route change, every update's packets, verdict, reason and version, and
  every packet sent and delivered, in order, with its identity, reason and the receiver's version
  and verdict after.
- Positions and forces at G12's FLOAT64 tier (atol 1e-6): the state at every boundary, the
  applied and nominal force of every step, and the policy and damping each update leaves
  committed. (On Windows the largest gaps over the run were 4.8e-9 for the states, 1.4e-8 for
  the forces and 1.8e-10 for the policy, from 2.8e-16 at G12's 60 ticks.)
- The energy accounts, which G12 does not have, so their tier is stated here (``ENERGY_RTOL``):
  - each sum (work, heat, kinetic change) within 1e-9 of the sum of its terms' magnitudes: 1e-9 is
    the golden's tier after a linear solve (G5 to G10), and every step's force comes out of the
    learner's solves; the magnitudes, not the sum, set the scale because the kinetic change
    telescopes to almost nothing;
  - each update's shaping jump, ``V_new(x) - V_old(x)`` at the commit, within 1e-9 of the larger
    potential: it is the difference of two potentials, each at that tier;
  - the residuals are not compared with each other. Each is the round-off left after the balance
    closes (about 7e-15 against 7.9 J of work), so each side is checked at round-off on its own,
    as libcvc's test checks the native one.
- The packets' byte counts within ``BYTES_RTOL``, not bit for bit. A packet's JSON length is the
  sum of its doubles' shortest reprs, which change length with the doubles' last bits (G9 counts
  bytes only after rounding to 2^-24 for this reason, §4.4). Measured on Windows: within 0.64 %
  (94 of 14,800 bytes). The first export of each agent is left out: made from one update block,
  every bootstrap member resamples the same block, so the covariance is zero up to round-off, and
  each side's residues (about 1e-36, written in 21 characters where an exact 0.0 takes 3) land in
  different entries (2516 bytes against 1765). In this runner byte counts only count against the
  budget, which never binds; no packet was skipped on either side.

**Known difference (libcvc 4.0.10 and 4.0.11).** libcvc's ``coph_learner.cpp`` books an update's
shaping jump with the goal as the target, where ``Learner.shaping_energy`` uses
``control_target``: the routed controller's navigation target, its last waypoint
(``coph_learner_state.navigation_target`` in the C++). Every native jump equals torch's potential
difference at the goal, so ``test_the_shaping_jumps_match`` checks that and reports an expected
failure for exactly that cause; it passes once libcvc books the jump at the navigation target.

**Sums.** ``coph_energy`` adds its terms one by one in order. Python 3.12's ``sum`` of floats is
compensated (Neumaier), so it can differ from that in the last bit; ``_fold`` adds the same way
the C++ does, and every sum here that stands for a native total uses it.

**Running it.** The run takes about 4 minutes on a CI runner (5 on an idle Windows box), almost
all of it torch, so these tests carry the
``coph_parity`` marker: CI's test matrix deselects them and its ``coph-parity`` job runs them. The
quick tests (the draws, the configuration) run everywhere. Locally::

    python -m pytest tests/coph/test_native_parity.py

with a pycvc that has ``NavCophFleet`` importable: cvcpkg's ``pycvc-cp3XX`` 4.0.10 or later on
Linux and macOS (``cvcpkg install-deps cvcpkg/recipes/grl-snam-cp312``, as CI does); on Windows,
where the catalog has no pycvc, a libcvc build tree with ``CVC_BUILD_PYCVC=ON``, its
``build/bindings/pycvc`` and ``bindings/pycvc/ctest_site`` on ``PYTHONPATH`` and its DLL
directories in ``CVC_DLL_DIRS``, as libcvc's own ctest runs pycvc. Without one the module skips,
with its reason.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pycvc = pytest.importorskip("pycvc", reason="pycvc is not installed (libcvc's Python bindings)")
if not hasattr(pycvc, "NavCophFleet"):
    pytest.skip(
        "pycvc lacks NavCophFleet (C6 of libcvc's NAV-COPH-ROADMAP.md, libcvc 4.0.10 and later)",
        allow_module_level=True,
    )

from grl_snam.coph.cooperative import CommunicationConfig  # noqa: E402
from grl_snam.coph.crossing_demo import CrossingLearner, configuration, specification  # noqa: E402
from grl_snam.coph.model import potential, tensor  # noqa: E402
from grl_snam.coph.staggered_demo import execute  # noqa: E402
from grl_snam.tools.coph_golden_episode import ARM, SEED, TIER, GoldenWorld, noise  # noqa: E402

STEPS = 2000  # the run's cap, as in libcvc's long run; both agents arrive well before it
FLEET_SEED = 7  # the native fleet's draws, as libcvc's long run and test_pycvc_nav_coph.py seed it
COMMUNICATION = dict(byte_budget=4000000, ttl=300.0)  # G12's
ENERGY_RTOL = 1e-9
BYTES_RTOL = 0.02
RUN = pytest.mark.coph_parity  # the tests that need the two runs (about 4 minutes)


def _fold(values) -> float:
    """``values`` added one by one, left to right, as ``coph_energy`` adds them (not ``sum``,
    which compensates from Python 3.12 on)."""
    total = 0.0
    for v in values:
        total += v
    return total


class FleetDraws:
    """``std::mt19937(seed)`` and libcvc's ``detail::pick_below`` (``seeded_draw.h``).

    Python's ``random.Random`` is MT19937 and ``getrandbits(32)`` is one tempered output, so it
    only needs the C++ seeding (``init_genrand``) put in its state."""

    def __init__(self, seed: int):
        mt = [seed & 0xFFFFFFFF]
        for i in range(1, 624):
            mt.append((1812433253 * (mt[-1] ^ (mt[-1] >> 30)) + i) & 0xFFFFFFFF)
        self._rng = random.Random()
        self._rng.setstate((3, (*mt, 624), None))

    def raw(self) -> int:
        return self._rng.getrandbits(32)

    def below(self, n: int) -> int:
        """A whole number in [0, n): Lemire's multiply and reject, as ``pick_below``."""
        m = self.raw() * n
        if m & 0xFFFFFFFF < n:
            threshold = ((1 << 32) - n) % n
            while m & 0xFFFFFFFF < threshold:
                m = self.raw() * n
        return m >> 32

    def blocks(self, blocks: int, members: int) -> list[list[int]]:
        """``coph_draw_blocks``: ``members`` lists of ``blocks`` indices in [0, blocks)."""
        return [[self.below(blocks) for _ in range(blocks)] for _ in range(members)]


class ParityLearner(CrossingLearner):
    """``CrossingLearner`` whose exports resample with the native fleet's draws.

    ``bootstrap_field`` makes a numpy generator per bootstrap and calls ``integers(0, B, B)`` once
    per ensemble member. At the first such call of an export, ``B`` is known, and both
    bootstraps' indices are drawn from ``draws`` at once, as ``coph_export`` draws them."""

    draws: FleetDraws | None = None  # set for each run
    exports = 0  # exports that drew

    def export(self, x, recipient):
        members = self.communication.ensemble_size
        drawn: list[list[list[int]]] = []
        made: list[int] = []
        original = np.random.default_rng

        def make(_seed):
            k = len(made)
            made.append(k)
            assert k < 2, "an export made a third generator"

            class Drawn:
                def integers(self, low, high, size):
                    if not drawn:
                        drawn.extend([ParityLearner.draws.blocks(high, members) for _ in range(2)])
                        ParityLearner.exports += 1
                    member = drawn[k].pop(0)
                    assert low == 0 and high == size == len(member), (low, high, size)
                    return np.asarray(member, dtype=np.int64)

            return Drawn()

        np.random.default_rng = make
        try:
            packet = super().export(x, recipient)
        finally:
            np.random.default_rng = original
        if drawn:
            assert not drawn[0], "the first bootstrap left draws unused"
            assert not drawn[1] or len(made) == 1, "the second bootstrap left draws unused"
        return packet


@pytest.fixture(scope="module")
def spec():
    return specification(SEED, steps=STEPS)


@pytest.fixture(scope="module")
def torch_run(spec):
    ParityLearner.draws, ParityLearner.exports = FleetDraws(FLEET_SEED), 0
    return execute(
        spec, ARM, CommunicationConfig(**COMMUNICATION), audit=False,
        learner_factory=ParityLearner, world_factory=GoldenWorld, config=configuration(STEPS),
    )  # fmt: skip


@pytest.fixture(scope="module")
def native_run(spec):
    fleet = pycvc.NavCophFleet(
        {"steps": STEPS}, dict(COMMUNICATION),
        [{"initial": spec["initials"][i], "goal": spec["goals"][i]} for i in range(2)],
        senders=[0, 1], seed=FLEET_SEED,
    )  # fmt: skip
    done = fleet.run_crossing(
        {"damping": spec["damping"], "obstacles": [list(o) for o in spec["obstacles"]],
         "seeds": [2 * spec["seed"], 2 * spec["seed"] + 1], "noise": noise},
    )  # fmt: skip
    assert done, "the native fleet stopped before every agent was done"
    return fleet


def _same(mine: list, theirs: list, what: str) -> None:
    """Two records equal, item for item; the first difference otherwise."""
    for k, (a, b) in enumerate(zip(mine, theirs)):
        assert a == b, f"{what}, item {k}: torch {a!r} vs native {b!r}"
    assert len(mine) == len(theirs), f"{what}: torch has {len(mine)} items, native {len(theirs)}"


def _close(mine, theirs, tier: dict, what: str) -> None:
    """Every double of ``mine`` within ``tier`` of ``theirs``."""
    a, b = np.asarray(mine, dtype=float), np.asarray(theirs, dtype=float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    bad = np.argwhere(np.abs(a - b) > tier["rtol"] * np.abs(b) + tier["atol"])
    if len(bad):
        k = tuple(bad[0])
        raise AssertionError(f"{what}: at {k} torch {a[k]!r} vs native {b[k]!r}")


# ---------------------------------------------------------------------------------------------
# The draws and the setup (quick)


def test_the_draws_are_std_mt19937s():
    """The C++ standard's check of ``std::mt19937`` ([rand.predef]): default seed 5489, the
    10000th output is 4123659995. ``below`` stays in range, its rejection loop included."""
    d = FleetDraws(5489)
    for _ in range(9999):
        d.raw()
    assert d.raw() == 4123659995
    d = FleetDraws(FLEET_SEED)
    sizes = [n for n in (1, 2, 3, 7, 1000, 2**31 + 1) for _ in range(50)]
    assert all(0 <= d.below(n) < n for n in sizes)


def test_both_sides_run_the_same_configuration():
    """The native profile with ``steps`` is the torch runner's ``Config``, and the native
    communication is ``CommunicationConfig`` with G12's budget and ttl, field for field."""
    native = pycvc.nav_coph_config({"steps": STEPS})
    mine = asdict(configuration(STEPS))
    missing = sorted(set(native) - set(mine))
    assert not missing, f"native configuration fields torch's Config lacks: {missing}"
    differ = {k: (mine[k], v) for k, v in native.items() if json.dumps(mine[k]) != json.dumps(v)}
    assert not differ, f"configuration fields that differ (torch, native): {differ}"

    comm = asdict(CommunicationConfig(**COMMUNICATION))
    profile = pycvc.nav_coph_communication_profile()
    profile.update(COMMUNICATION)
    assert set(profile) <= set(comm), sorted(set(profile) - set(comm))
    differ = {k: (comm[k], v) for k, v in profile.items() if comm[k] != v}
    assert not differ, f"communication fields that differ (torch, native): {differ}"


# ---------------------------------------------------------------------------------------------
# The run


@RUN
def test_each_agent_reaches_its_goal_at_the_same_step(torch_run, native_run):
    for i in range(2):
        outcome = torch_run["agents"][i]
        mine = dict(success=outcome["success"], hit=outcome["collision"],
                    steps=len(torch_run["trajectories"][i]),
                    boundaries=len(torch_run["samples"][i]))  # fmt: skip
        theirs = dict(success=native_run.success(i), hit=native_run.hit(i),
                      steps=native_run.energy(i)["steps"],
                      boundaries=len(native_run.samples(i)))  # fmt: skip
        assert mine == theirs, f"agent {i}: torch {mine} vs native {theirs}"
        assert mine["success"] and not mine["hit"], f"agent {i} did not reach its goal: {mine}"
    assert ParityLearner.exports > 0, "no export drew: the draws went untested"


@RUN
def test_every_decision_matches(torch_run, native_run):
    """G12's decisions, over the whole run, bit for bit."""
    for i in range(2):
        mine = [[s["stage"], s["version"], bool(s["done"])] for s in torch_run["samples"][i]]
        theirs = [[s["stage"], s["version"], s["done"]] for s in native_run.samples(i)]
        _same(mine, theirs, f"agent {i}'s samples [stage, version, done]")

        mine = [
            [t["tick"], m.get("reason"), m.get("route_reason"),
             [int(n) for n in m.get("route_nodes") or []], [float(w) for w in m.get("waypoint") or ()],
             int(m.get("guard_steps", 0)), bool(m.get("route_changed", False))]
            for t in torch_run["trajectories"][i] for m in [t["navigation"]]
        ]  # fmt: skip
        theirs = [
            [c["tick"], m["reason"], m["route_reason"], list(m["route_nodes"]),
             [float(w) for w in m["waypoint"]], m["guard_steps"], m["route_changed"]]
            for c in native_run.controls(i) for m in [c["meta"]]
        ]  # fmt: skip
        _same(mine, theirs, f"agent {i}'s controls [tick, reason, route_reason, route_nodes, "
              "waypoint, guard_steps, route_changed]")  # fmt: skip

        mine = [[u["tick"], list(u["packets"]), bool(u["diagnostic"]["accepted"]),
                 u["diagnostic"]["reason"], u["diagnostic"]["version_after"]]
                for u in torch_run["updates"][i]]  # fmt: skip
        theirs = [[u["tick"], list(u["packets"]), u["report"]["accepted"], u["report"]["reason"],
                   u["report"]["version_after"]] for u in native_run.updates(i)]  # fmt: skip
        _same(mine, theirs, f"agent {i}'s updates [tick, packets, accepted, reason, version]")


@RUN
def test_the_trajectories_match_at_g12s_tier(torch_run, native_run):
    """G12's FLOAT64 tier (atol 1e-6) for the states and forces, over the whole run, and for
    what each update leaves committed: the policy and the damping."""
    for i in range(2):
        updates, reports = torch_run["updates"][i], native_run.updates(i)
        _close([[*u["diagnostic"]["policy"], u["diagnostic"]["damping"]] for u in updates],
               [[*r["report"]["policy_after"], r["report"]["damping_after"]] for r in reports],
               TIER, f"agent {i}'s committed policy and damping")  # fmt: skip
        _close([s["x"] for s in torch_run["samples"][i]],
               [s["x"] for s in native_run.samples(i)], TIER, f"agent {i}'s states")  # fmt: skip
        _close([t["u"] for t in torch_run["trajectories"][i]],
               [c["u"] for c in native_run.controls(i)], TIER, f"agent {i}'s applied forces")  # fmt: skip
        _close([t["nominal"] for t in torch_run["trajectories"][i]],
               [c["meta"]["proposed"] for c in native_run.controls(i)], TIER,
               f"agent {i}'s nominal forces")  # fmt: skip


@RUN
def test_the_energy_accounts_match(torch_run, native_run):
    """Each step's balance at the world's damping, summed in step order as ``coph_energy`` sums
    it: work, heat and kinetic change at ``ENERGY_RTOL``, each residual at round-off."""
    for i in range(2):
        theirs = native_run.energy(i)
        steps = [t["energy"] for t in torch_run["trajectories"][i]]
        assert len(steps) == theirs["steps"], f"agent {i}: {len(steps)} vs {theirs['steps']} steps"
        mine = {}
        for key in ("work", "heat", "kinetic_change", "residual"):
            terms = [s[key] for s in steps]
            mine[key] = _fold(terms)
            if key == "residual":
                continue
            scale = sum(abs(t) for t in terms)
            assert abs(mine[key] - theirs[key]) <= ENERGY_RTOL * scale, (
                f"agent {i}'s {key}: torch {mine[key]!r} vs native {theirs[key]!r} "
                f"(its terms' magnitudes sum to {scale})"
            )
        for side, account in (("torch", mine), ("native", theirs)):
            assert account["work"] > 1.0, f"agent {i}'s {side} work: {account}"
            assert abs(account["residual"]) <= 1e-9 * (
                account["work"] + account["heat"]
            ), f"agent {i}'s {side} residual is not at round-off: {account}"


@RUN
def test_the_shaping_jumps_match(spec, torch_run, native_run):
    """Each update's shaping jump and their sums in the energy accounts.

    The torch jump is rebuilt from the update's snapshots first (``Learner.shaping_energy`` on the
    newest stage), so the same potentials can be taken at the goal as well, which is where
    libcvc 4.0.10 and 4.0.11 take them (the module docstring's known difference)."""
    cfg = configuration(STEPS)

    def energy(snap, q, target):
        s = snap["stages"][-1]
        return float(potential(tensor(q), tensor(target), tensor(s["weights"]),
                               tensor(s["centers"]), cfg.rbf_width, tensor(snap["policy"]),
                               snap["geometry"], cfg))  # fmt: skip

    off_target, off_goal, sums = [], [], []
    for i in range(2):
        updates, reports = torch_run["updates"][i], native_run.updates(i)
        assert len(updates) == len(reports), f"agent {i}: {len(updates)} vs {len(reports)} updates"
        native = [r["report"]["shaping_jump"] for r in reports]
        assert native_run.energy(i)["shaping_jumps"] == _fold(native)
        scales = []
        for k, (u, theirs) in enumerate(zip(updates, native)):
            q = torch_run["samples"][i][u["tick"]]["x"][:2]
            pre, post = u["pre"], u["post"]
            target = [energy(s, q, s["stages"][-1]["control_target"]) for s in (pre, post)]
            goal = [energy(s, q, spec["goals"][i]) for s in (pre, post)]
            scale = max(map(abs, target + goal))
            mine = u["diagnostic"]["shaping_jump"]
            assert (
                abs((target[1] - target[0]) - mine) <= 1e-12 * scale
            ), f"agent {i}, update {k}: the snapshots do not rebuild torch's shaping jump"
            where = f"agent {i}, update {k} (tick {u['tick']})"
            if abs(mine - theirs) > ENERGY_RTOL * scale:
                off_target.append(f"{where}: torch {mine!r} vs native {theirs!r}")
            if abs((goal[1] - goal[0]) - theirs) > ENERGY_RTOL * scale:
                off_goal.append(f"{where}: torch at the goal {goal[1] - goal[0]!r} vs {theirs!r}")
            scales.append(scale)
        mine = _fold(u["diagnostic"]["shaping_jump"] for u in updates)
        if abs(mine - _fold(native)) > ENERGY_RTOL * sum(scales):
            sums.append(f"agent {i}: torch {mine!r} vs native {_fold(native)!r}")
    if off_target and not off_goal:
        pytest.xfail(
            f"libcvc books {len(off_target)} shaping jumps at the goal, not at the navigation "
            f"target (coph_learner.cpp's update; torch's control_target); first: {off_target[0]}"
        )
    assert not off_target, f"{len(off_target)} shaping jumps differ; first: {off_target[0]}"
    assert not sums, f"the energy accounts' shaping jumps differ: {sums}"


@RUN
def test_the_packets_match(torch_run, native_run):
    """Every packet sent and delivered, in order: identities, reasons, the receiver's version
    and verdict after its update bit for bit; byte counts within ``BYTES_RTOL``."""

    def events(run, agent_key):
        out, sent = [], []
        for e in run:
            if e["kind"] == "sent":
                out.append(["sent", e["sender"], e["receiver"], e["packet"]])
                sent.append(e)
            elif e["kind"] == "delivered":
                out.append(["delivered", e["sender"], e["receiver"], e["packet"], e["reason"],
                            e.get("version_after"), e.get("accepted")])  # fmt: skip
            elif e["kind"] == "activation":
                out.append(["activation", e[agent_key]])
            else:
                out.append([e["kind"], e.get("sender"), e.get("receiver")])
        return out, sent

    mine, mine_sent = events(torch_run["events"], "agent")
    theirs, theirs_sent = events(native_run.events(), "sender")
    _same(mine, theirs, "the events")
    kinds = {e[0] for e in mine}
    assert {"sent", "delivered"} <= kinds, f"packets were sent and delivered: {kinds}"

    floor = CommunicationConfig(**COMMUNICATION).covariance_floor
    packets = {p["identity"]: p for p in torch_run["packets"]}
    compared = 0
    for a, b in zip(mine_sent, theirs_sent):
        cov = np.asarray(packets[a["packet"]]["covariance"])
        if np.abs(cov - floor * np.eye(len(cov))).max() < 1e-20:  # zero up to round-off
            assert a["time"] == 0.0, f"{a['packet']}: a round-off covariance after the first export"
            continue
        assert (
            abs(a["bytes"] - b["bytes"]) <= BYTES_RTOL * b["bytes"]
        ), f"{a['packet']}: torch {a['bytes']} bytes vs native {b['bytes']}"
        compared += 1
    assert compared >= len(mine_sent) - 2, f"only {compared} of {len(mine_sent)} byte counts"
