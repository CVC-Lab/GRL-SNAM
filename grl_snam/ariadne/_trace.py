"""``live --record-trace`` / ``--replay-trace``: a session's inputs, recorded and replayed exactly.

This is R49, the Laboratory's live/replay harness (the engagement docs' Laboratory, §7 and §9,
Phase 6), on libcvc's world traces (OW7j: libcvc's docs/INPUT_TRACE.md and ARIADNE_WORLDS.md). The
arms are vehicles of the document's own world (:func:`grl_snam.ariadne.live.make_fleet`), so the
trace is the world's: libcvc's input trace, ``cvc.input_trace/v1``, with the world's header
(``AriApp.world_trace_header``: the document and its sha256, the prefix, the world's clock) and the
world's own verbs as events (``WorldEntities.record``: each arm's spawn and goal, a Retarget's
goals). Beside them it holds every write to the ``nav``, ``nav_plant``, ``nav_grid`` and ``world``
keys and to ``scene.world.source``, stamped by the world clock's tick, and the world's state hash
(``AriApp.world_state_hash``: the physics and every entity's pose, goal, command and intent) after
each tick. A run on the world clock is a function of exactly those, so a replay reproduces the
session tick for tick, and a replay with another policy shows where the trajectory departs.

- **Recording** starts at the world's tick 0 (:func:`grl_snam.ariadne.live.fresh_world`), before
  the arms are spawned, so their spawns are the trace's first events. The world is paused and
  steps a navigator tick a frame (``step_world``); its hash is checked after each tick, before
  that tick's verbs (a Retarget's goals, the UI's writes).
- **The header's** ``meta`` holds the arms (each one's spec and its ``.cvcnav``'s sha256), the
  start, the goal, the seed, the plant and the frame: ``scale``, the world's nav scale. A world
  trace does not record ``WorldEntities.set_nav_scale`` yet, so the replay sets it from ``meta``
  (and libcvc's own replay, ``pycvc.world_trace_replay``, plans at the world's default scale, not
  the arms').
- **Replaying** puts the app's clock in replay mode. The replay makes the arms itself, with its own
  arms' policies (the start tick's events are their spawns); the player writes the recorded sets
  into the tree at their ticks, hands back the later events, which go to the world
  (``AriApp.apply_trace_event``), and every recorded hash is compared. A seek backwards loads the
  document again (the world's entities are numbered from 1 again) and runs from tick 0.
"""

from __future__ import annotations

import json

try:  # pragma: no cover - depends on the installed bindings
    import pycvc

    HAS_TRACE = all(
        hasattr(pycvc, k) for k in ("input_trace_recorder", "input_trace_player")
    ) and all(
        hasattr(pycvc.AriApp, k)
        for k in ("world_trace_header", "world_state_hash", "apply_trace_event")
    )  # fmt: skip
except Exception:  # noqa: BLE001 - no pycvc
    pycvc = None
    HAS_TRACE = False

INSTALL = (
    "a pycvc with libcvc's world traces (OW7j): pycvc.input_trace_recorder and "
    "input_trace_player, AriApp.world_trace_header, world_state_hash and apply_trace_event"
)
#: The keys a trace records (below the host's prefix), and the ones it leaves out: what the world
#: publishes about itself, and what the generated_world node does (its status, stats and job).
#: The world is the document's: the world on (scene.world.source), the grid's crop (nav_grid) and
#: the generator's settings (world.*).
WATCH = ("nav", "nav_plant", "scene.world.source", "nav_grid", "world")
IGNORE = ("nav.agents", "nav.settings", "world.stats", "world.status", "world.progress",
          "world.phase", "world.busy", "world.pending", "world.generators")  # fmt: skip


def _under(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def state_hash(host) -> str:
    """The host's world's state hash (``AriApp.world_state_hash``)."""
    return host.runtime.world_state_hash()


class Recorder:
    """Records the session on the host's world to ``path``, a world trace. Make it at the world's
    tick 0 (:func:`grl_snam.ariadne.live.fresh_world`), before the arms are spawned: it describes
    the world with ``meta`` in the header and records the world's verbs from then on. Each tick:
    :meth:`check` once the world has stepped it, before that tick's verbs; :meth:`finish` at the
    end."""

    def __init__(self, host, path, *, world_id: str, seed: int, meta: dict):
        self.host = host
        self.clock = host.app.world_clock()
        header = host.runtime.world_trace_header(world_id=world_id, seed=int(seed),
                                                 meta=json.dumps(meta))  # fmt: skip
        self.rec = pycvc.input_trace_recorder(
            host.app,
            self.clock,
            [_under(host.prefix, k) for k in WATCH],
            [_under(host.prefix, k) for k in IGNORE],
            True,
            False,
        )  # skip what the world publishes about itself (telemetry); stamp writes as they land
        self.rec.start(header, str(path))
        host.entities.record(self.rec)
        self.path = str(path)

    def tick(self) -> int:
        return int(self.clock.tick())

    def check(self) -> None:
        self.rec.check(state_hash(self.host))

    def finish(self) -> str:
        h = state_hash(self.host)
        self.rec.finish(h)
        self.host.entities.record(None)
        return h


def read(path):
    """The trace at ``path``, its header (a dict) and its ``meta`` (a dict)."""
    trace = pycvc.input_trace.read(str(path))
    header = json.loads(trace.header.to_json())
    meta = header.get("meta") or {}
    if isinstance(meta, str):
        meta = json.loads(meta or "{}")
    return trace, header, meta


class Player:
    """Plays a trace back on the host's world (``meta``: the header's, the port's own):
    :meth:`rewind` (the app's clock in replay mode at the start tick, the header's settings
    written to the tree), then a tick at a time: :meth:`verify` the world's hash where the trace
    holds one, :meth:`due` (the sets go to the tree, the events come back), :meth:`step` the
    clock on a tick's quanta; the world follows the clock at the next frame."""

    def __init__(self, host, trace, header, meta=None):
        self.host, self.trace, self.header = host, trace, header
        self.meta = dict(meta or {})
        self.start_tick = int(header.get("start_tick", 0))
        end = trace.end
        last = max((int(trace.records[k].tick) for k in range(trace.record_count())), default=0)
        self.end_tick = int(end.tick) if end.present else max(last, self.start_tick)
        self.clock = host.app.world_clock()
        self.play = pycvc.input_trace_player(host.app, self.clock, trace)
        #: The trace's quantum (s), the clock's when it was recorded.
        self.fixed_dt = float(header.get("fixed_dt", 0.0) or 0.0)

    def rewind(self) -> None:
        self.play.rewind()

    def done(self) -> bool:
        return bool(self.play.done())

    def tick(self) -> int:
        return int(self.clock.tick())

    def verify(self, hash_fn) -> None:
        """The world's hash (``hash_fn()``) against the trace's at this tick, if it holds one."""
        if self.play.expected_hash():
            self.play.verify(hash_fn())

    def due(self) -> list:
        """The records due at this tick: the sets written to the tree, the events returned."""
        return list(self.play.apply_due())

    def step(self, quanta: int) -> None:
        """The clock ``quanta`` on (no further than the trace's last tick)."""
        for _ in range(int(quanta)):
            if self.play.done():
                break
            self.play.next_quantum()

    @property
    def compared(self) -> int:
        """The hashes compared so far."""
        return int(self.play.compared())

    def matched(self) -> bool:
        """Every hash compared matched, the end's among them."""
        return bool(self.play.matched())

    def first_divergence(self) -> int | None:
        """The tick of the first hash that did not match, or None while every hash compared so far
        matched (:meth:`matched` is the whole trace's: the end's hash too)."""
        if not self.play.diverged():
            return None
        return int(self.play.first_divergence())
