"""grl-snam ariadne coph's walkthrough and claim labels, without pycvc_gl: the gate's count, the
camera's fit to the room the docked panels leave, the tour's steps from an episode, and the tour
playing over the transport (a stand-in host and view)."""

from __future__ import annotations

import math
import os
import shutil

import numpy as np
import pytest

from grl_snam.ariadne import coph
from grl_snam.coph import feed
from grl_snam.coph.timeline import Timeline

STEPS = 50  # 6 s: agent 1 senses the middle door at 4.0 s; agent 0 hears of it at 4.8 s


@pytest.fixture(scope="module")
def timelines():
    out = []
    for arm in feed.DEFAULT_ARMS["crossing"]:
        messages = []
        feed.run("crossing", arm, 76000, STEPS, sink=messages.extend)
        spec = feed.job("crossing", arm, 76000, STEPS)[0]
        out.append(Timeline("crossing", spec, arm, label=coph.label(arm)).ingest(messages))
    return out


def test_the_gate_kept_every_update(timelines):
    kept, rejected, worse, rise = coph.gate_counts(timelines)
    total = sum(len(a.updates) for tl in timelines for a in tl.agents)
    assert kept == total > 0 and rejected == 0
    assert 0 <= worse <= kept and 0.0 <= rise < coph.slack()
    assert coph.gate_counts(timelines, t=0.0)[0] < kept  # counted up to the play head
    line = coph.gate_line(timelines)
    assert "can't reject" in line and f"{kept} kept, 0 rejected" in line
    assert coph.GATE_REFERENCE in line


def test_a_rejection_is_counted(timelines):
    off = timelines[0]
    agent = off.agents[0]
    u = agent.updates[-1]
    agent.updates.append((u[0], u[1] + 8, False, "validation_or_feasibility", 0.0, [], u[6], {}))
    try:
        assert coph.gate_counts(timelines)[1] == 1
    finally:
        agent.updates.pop()


def test_the_labels_name_the_reference_and_its_seed_counts():
    assert "2 seeds x 4 arms" in coph.REFERENCE["crossing"]
    assert "16/16 goals" in coph.REFERENCE["crossing"] and "27.1 m" in coph.REFERENCE["crossing"]
    assert "4 scenes x 8 arms" in coph.REFERENCE["hazard"]
    assert "4.6" in coph.REFERENCE["hazard"] and "68.1" in coph.REFERENCE["hazard"]
    for text in coph.UNESTABLISHED.values():
        assert "replay" in text and "field fitting" in text and "adaptive-rate" in text


def _project(pose, width, height, point):
    """Pixel (u, v) of ground ``point`` under the orbit ``pose`` (pinhole, v down), with numpy:
    a check on coph.project."""
    az, el = math.radians(pose["azimuth"]), math.radians(pose["elevation"])
    c = np.array([pose["center.x"], pose["center.y"], pose["center.z"]])
    eye = c + pose["distance"] * np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    )
    fwd = (c - eye) / np.linalg.norm(c - eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    p = np.array([point[0], point[1], 0.0]) - eye
    f = 0.5 * height / math.tan(math.radians(coph.VFOV) / 2)
    z = p @ fwd
    return 0.5 * width + f * (p @ right) / z, 0.5 * height - f * (p @ up) / z


@pytest.mark.parametrize("size", [(1600, 900), (1920, 1080), (1024, 768)])
def test_the_overview_fits_the_room_the_panels_leave(size):
    w, h = size
    work = h - coph.MENU_PX
    region = (8.0, (1 - coph.RIGHT) * w - 8.0, coph.MENU_PX + coph.TOP * work + 8.0,
              h - coph.BOTTOM * work - 8.0)  # fmt: skip
    box = (-1.0, 30.0, -1.0, 10.2)  # both floors and their nameplates
    pose = coph.fit(w, h, box, region)
    corners = [_project(pose, w, h, (x, y)) for x in box[:2] for y in box[2:]]
    for u, v in corners:
        assert region[0] - 1 <= u <= region[1] + 1 and region[2] - 1 <= v <= region[3] + 1
    u, v = _project(pose, w, h, (0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])))
    assert abs(u - 0.5 * (region[0] + region[1])) < 0.05 * w
    assert abs(v - 0.5 * (region[2] + region[3])) < 0.05 * h


def test_tour_steps_read_the_episode(timelines):
    steps = coph.tour_steps("crossing", timelines, 76000, "severe")
    assert len(steps) == 7  # no pass-through step: at 6 s the agents are 12 m apart
    assert "4.0 s" in steps[1].caption and "4.8 s" in steps[1].caption
    ends = [s.until for s in steps if s.until is not None]
    assert ends == sorted(ends)
    assert steps[-1].learn == (0, "field")
    assert steps[0].idle == 0.25 and all(s.idle > 0 for s in steps)


def _crossed(timelines):
    """A copy of the CoPH arm whose agent 1 is moved onto agent 0 at 3 s (a pass-through)."""
    import copy

    tl = copy.deepcopy(timelines[1])
    a0, a1 = tl.agents
    for k, (t, x, *rest) in enumerate(a1.poses):
        if abs(t - 3.0) < 0.07:
            a1.poses[k] = (t, list(tl.state(0, t).q) + list(x[2:]), *rest)
    a1._dirty = True
    return tl


def test_passing_finds_where_the_agents_overlap(timelines):
    assert coph.passing(timelines[1]) is None
    assert coph.overlapping(timelines, 3.0) == []
    crossed = _crossed(timelines)
    assert coph.passing(crossed) == pytest.approx(3.0, abs=0.07)
    assert coph.overlapping([timelines[0], crossed], coph.passing(crossed)) == [crossed.label]
    steps = coph.tour_steps("crossing", [timelines[0], crossed], 76000, "severe")
    assert len(steps) == 8
    assert any("pass through each other" in s.caption and s.view[0] == "spot" for s in steps)


class _Host:
    """The Host calls Transport and Tour make, over a dict."""

    def __init__(self):
        self.state, self.handlers, self.closed = {}, {}, False

    def set(self, key, value):
        self.state[key] = ("1" if value else "0") if isinstance(value, bool) else str(value)

    def get(self, key, default=None):
        return self.state.get(key, default)

    def get_bool(self, key, default=False):
        return self.state.get(key, "0") in ("1", "true")

    def get_float(self, key, default=math.nan):
        try:
            return float(self.state[key])
        except (KeyError, ValueError):
            return default

    def on(self, name, fn):
        self.handlers[name] = fn

    def request_close(self):
        self.closed = True


class _View:
    pose = None

    def pose_for(self, view):
        return {"center.x": float(len(view)), "distance": 10.0, "azimuth": -90.0}

    def set_pose(self, pose):
        self.pose = dict(pose)


def test_the_tour_plays_every_step_and_hands_the_run_back(timelines):
    host, view = _Host(), _View()
    for key in ("play.playing", "play.live", "view.learning"):  # as coph.ari's init sets them
        host.set(key, "1")
    transport = coph.Transport(host, "title")
    steps = coph.tour_steps("crossing", timelines, 76000, "severe")
    tour = coph.Tour(host, view, transport, steps, demo="crossing", shots="unused",
                     close_at_end=True)  # fmt: skip
    head = max(tl.duration for tl in timelines)
    n = len(steps)
    seen, shots, frozen, last = set(), 0, 0, None
    for _ in range(20000):
        driven = tour.frame(1.0 / coph.FPS, head)
        if driven:  # the page's checkboxes stay as it opened them: playing, live, Learning open
            assert host.get_bool("play.playing") and host.get_bool("play.live")
            assert host.get("view.learning") == "1"
        transport.tick(1.0 / coph.FPS, head, False, driven=driven)
        seen.add(host.get("tour.step"))
        now = (transport.t, tuple(sorted((view.pose or {}).items())))
        frozen += now == last  # neither the run nor the camera moved: a frozen frame
        last = now
        if tour.want_shot:
            shots, tour.want_shot = shots + 1, None
        if host.closed:
            break
    assert host.closed and host.get("tour.step") == "End of the walkthrough"
    assert {f"Step {i} of {n}" for i in range(1, n + 1)} <= seen and shots == n
    assert transport.t == pytest.approx(head)  # the run is shorter than the steps' ends
    assert frozen <= n  # at most a frame a step: the run plays on through holds, then drifts
    assert host.get("view.learning") == "1" and host.get("learn.agent") == "0"
    # Restart, then the presenter turns the walkthrough off: the tour hands the run back.
    host.handlers["tour_restart"]()
    assert transport.t == 0.0 and host.get("tour.step") == f"Step 1 of {n}"
    host.set("view.tour", "0")
    assert tour.frame(1.0 / coph.FPS, head) is False
    host.handlers["tour_next"]()  # Next resumes it at step 2
    assert host.get("view.tour") == "1" and host.get("tour.step") == f"Step 2 of {n}"


def test_playing_off_pauses_the_walkthrough_and_on_resumes_it(timelines):
    """The walkthrough plays with Playing on. Playing off holds the run, the camera and the step;
    Playing on carries on from there. A drag of the position slider hands the run back."""
    host, view = _Host(), _View()
    host.set("play.playing", True)
    host.set("play.live", True)
    transport = coph.Transport(host, "title")
    tour = coph.Tour(
        host,
        view,
        transport,
        coph.tour_steps("crossing", timelines, 76000, "severe"),
        demo="crossing",
    )
    head, dt = max(tl.duration for tl in timelines), 1.0 / coph.FPS
    for _ in range(4 * coph.FPS):
        transport.tick(dt, head, False, driven=tour.frame(dt, head))
    t, phase, pose = transport.t, (tour.index, tour.phase, tour.phase_t), dict(view.pose)
    assert t > 0.0
    host.set("play.playing", False)
    for _ in range(coph.FPS):
        assert tour.frame(dt, head) is True  # still the walkthrough's: it holds
        transport.tick(dt, head, False, driven=True)
    assert transport.t == t and (tour.index, tour.phase, tour.phase_t) == phase
    assert view.pose == pose and host.get("view.tour") == "1"
    host.set("play.playing", True)
    transport.tick(dt, head, False, driven=tour.frame(dt, head))
    assert transport.t > t or tour.phase_t > phase[2]
    assert host.get_bool("play.live")  # the walkthrough never left Live
    host.set("play.pos", 0.9)  # the presenter drags the slider
    transport.tick(dt, head, False, driven=True)
    assert tour.frame(dt, head) is False and host.get("view.tour") == "0"
    assert not host.get_bool("play.live")


def test_without_the_walkthrough_playing_plays_the_run(timelines):
    """With the walkthrough off, the transport plays the run itself at Speed."""
    host = _Host()
    host.set("play.playing", True)
    host.set("play.speed", 1.0)
    transport = coph.Transport(host, "title")
    head, dt = max(tl.duration for tl in timelines), 1.0 / coph.FPS
    for _ in range(coph.FPS):
        transport.tick(dt, head, False)
    assert transport.t == pytest.approx(1.0)


def test_the_recorder_needs_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.delenv("FFMPEG", raising=False)
    monkeypatch.setattr(coph.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="needs ffmpeg"):
        coph.Recorder(tmp_path / "r.mp4")


@pytest.mark.skipif(not (os.environ.get("FFMPEG") or shutil.which("ffmpeg")), reason="needs ffmpeg")
def test_the_recorder_writes_an_mp4_of_odd_sized_frames(tmp_path):
    rec = coph.Recorder(tmp_path / "r.mp4")
    for i in range(10):
        rec.write(np.full((49, 65, 3), 20 * i, np.uint8))
    assert rec.close() == 10 and (tmp_path / "r.mp4").stat().st_size > 0


def test_two_tours_relay_their_frames_into_one_recorder(monkeypatch):
    """walkthrough's pipe: each tour's PipeRecorder (here a thread) sends its frames, odd-sized,
    and the relay hands them on to the one recorder, trimmed to even sizes, in order."""
    import threading
    from multiprocessing.connection import Listener

    key = os.urandom(32)
    monkeypatch.setenv(coph.RECORD_KEY, key.hex())

    class Got:
        def __init__(self):
            self.frames = []

        def write(self, rgb):
            self.frames.append((rgb.shape, int(rgb[0, 0, 0])))

    class Proc:  # the tour's process: running until its thread is done
        def __init__(self, thread):
            self.thread = thread

        def poll(self):
            return None if self.thread.is_alive() else 0

        def wait(self):
            self.thread.join()
            return 0

    def tour(address, start, n):
        rec = coph.PipeRecorder(address)
        for i in range(n):
            rec.write(np.full((49, 65, 3), start + i, np.uint8))
        assert rec.close() == n

    got = Got()
    with Listener(authkey=key) as listener:
        for start, n in ((0, 4), (100, 3)):
            t = threading.Thread(target=tour, args=(listener.address, start, n))
            t.start()
            assert coph.relay(listener, got, Proc(t)) == 0
    assert got.frames == [((48, 64, 3), v) for v in (0, 1, 2, 3, 100, 101, 102)]


def test_a_tour_that_dies_before_connecting_ends_the_relay():
    from multiprocessing.connection import Listener

    class Dead:
        def poll(self):
            return 3

        def wait(self):
            return 3

    with Listener(authkey=b"k") as listener:
        assert coph.relay(listener, None, Dead()) == 3


def test_the_pose_tween_zooms_evenly_and_turns_the_short_way():
    a = {"azimuth": 170.0, "distance": 10.0, "center.x": 0.0}
    b = {"azimuth": -170.0, "distance": 40.0, "center.x": 4.0}
    mid = coph._lerp_pose(a, b, 0.5)
    assert mid["azimuth"] == pytest.approx(180.0) and mid["distance"] == pytest.approx(20.0)
    assert mid["center.x"] == pytest.approx(2.0)


def test_the_presenter_keeps_the_heat_map_they_chose_and_learning_stays_open(timelines):
    """A step chooses the heat map. Once the presenter changes it, later steps leave it as they
    set it; Restart hands it back to the tour. No step hides the Learning window: one that names
    an agent picks what it shows, and the presenter's Learning panels box is theirs."""
    host, view = _Host(), _View()
    host.set("view.learning", "1")
    transport = coph.Transport(host, "title")
    steps = coph.tour_steps("crossing", timelines, 76000, "severe")
    tour = coph.Tour(host, view, transport, steps, demo="crossing")
    head = max(tl.duration for tl in timelines)
    assert {s.learn is None for s in steps} == {True, False}  # some steps pick a chart, some not
    for _ in range(len(steps) - 1):
        tour.frame(1.0 / coph.FPS, head)
        host.handlers["tour_next"]()
        assert host.get("view.learning") == "1"
    host.set("view.learning", "0")  # the presenter closes it
    heat = "agent1" if steps[0].heat != "agent1" else "agent0"
    host.handlers["tour_restart"]()
    host.set("view.heat", heat)
    for _ in range(len(steps) - 1):
        tour.frame(1.0 / coph.FPS, head)
        host.handlers["tour_next"]()
        assert host.get("view.learning") == "0" and host.get("view.heat") == heat
    host.handlers["tour_restart"]()
    assert host.get("view.heat") == steps[0].heat and host.get("view.learning") == "0"


def test_the_run_plays_in_real_time_on_the_world_clock():
    """Each frame plays the world time that passed, as the One World demos' clock keeps it: a
    fixed dt comes back as it is, a slow frame is played on that frame (not spread over the next
    ones), a stall is cut to CATCHUP, and over uneven frames the run keeps to the wall clock."""
    pytest.importorskip("pycvc")
    world = coph.WorldTime()
    assert world.clock is not None  # libcvc's own clock, not the stand-in
    assert [world(1 / 30) for _ in range(5)] == pytest.approx([1 / 30] * 5)
    world = coph.WorldTime()
    frames = [0.016, 0.017, 0.016, 0.15, 0.016] * 40  # 60 Hz with a slow frame every fifth
    played = [world(dt) for dt in frames]
    assert played[3] == pytest.approx(0.15, abs=1e-9)  # the slow frame's time, on that frame
    assert sum(played) == pytest.approx(sum(frames), abs=1e-6)  # it keeps to the wall clock
    assert world(5.0) == pytest.approx(coph.CATCHUP)  # a hidden tab's 5 s: one capped frame
    assert world(1 / 60) == pytest.approx(1 / 60, abs=1e-9)  # and on in real time after it


def test_no_walkthrough_step_plays_faster_than_real_time(timelines):
    """Steps play in real time or in slow motion, never fast-forwarded (demo 2c's walkthrough:
    test_coph_coverage)."""
    steps = coph.tour_steps("crossing", timelines, 76000, "severe")
    assert all(s.speed <= 1.0 and s.idle <= 1.0 for s in steps)
    assert any(s.speed < 1.0 for s in steps)  # the two slow-motion moments stay
