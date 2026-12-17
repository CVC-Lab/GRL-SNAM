"""The ports' world is their document's world node, which libcvc's SceneWorld runs.

The first part reads the documents alone: each one the scrub, live, fleet and replay ports load
declares its worlds as scene nodes (``world: data``, ``generated``, ``flat``) and picks the one on
with ``scene: world: { source }``, and none picks a world in its ``init:`` (no ``run.*``, no
``world.*``). The rest load them headless (pycvc's AriApp), so it skips without pycvc_gl's Python
host and its multi-car template (pycvc-gl 3.7.12+), as tests/test_ariadne_live_arms.py does:

- the navigator's grid a port drives on is SceneWorld's (``pycvc.AriApp.grid``), node for node;
- choosing a world is a change to the document (its ``scene.world.source``, a generator setting,
  another city in its ``data.city``), and a key a port once read (``run.world``) does nothing;
- what a drawn host makes in AriApp.grid's place (``_world.made_grid``) is SceneWorld's grid,
  sample for sample, and GRL_SNAM_ARIADNE_GL=1 checks an offscreen host against what SceneWorld
  publishes (on a pycvc whose AriApp reads a drawn host's world, that nothing is made beside it);
- a generated world's geometry is SceneWorld's own, never generated again in Python;
- a page takes its world in a frame (``_world.when_ready``), or why its city did not come;
- while another world is on, the city the document names is not downloaded.

Austin's data world needs the installed bundle (``scene-austin-south-small``); without one those
tests skip.
"""

from __future__ import annotations

import os
import re
import time
import types
from pathlib import Path

import numpy as np
import pytest

from grl_snam.ariadne import _host, _world

DOCS = ("scrub.ari", "live.ari", "fleet.ari", "replay.ari")


# ── the documents ──────────────────────────────────────────────────────────────────────────────


def _doc(name) -> str:
    return (Path(_host.DOCS) / name).read_text()


@pytest.mark.parametrize("name", DOCS)
def test_each_document_declares_its_worlds_as_nodes(name):
    text = _doc(name)
    scene = text[text.index("\nscene:") :]
    assert re.search(r"^  world: \{ source: data, cell: 2 \}", scene, re.M)
    worlds = re.findall(r"\bworld: (data|generated|flat)\b", scene)
    assert {"data", "generated", "flat"} <= set(worlds)
    assert "source: { data: city }" in scene and "type: generated_world" in scene
    # The generator's settings are the node's, and every world node is in the physics world.
    gen = scene[scene.index("- node: gen") : scene.index("- node: square")]
    for k in ("seed: 7", "half: 500", "water_level: -4", "buildings: 160"):
        assert k in gen
    assert gen.count("body: {}") == 1 and "visible:" not in scene


@pytest.mark.parametrize("name", DOCS)
def test_no_document_picks_a_world_in_its_init(name):
    text = _doc(name)
    init = text[text.index("init: |") : text.index("\n\n", text.index("init: |"))]
    assert not re.search(r'"run\.(world|uri|data_path|crop)"', init)
    assert not re.search(r'"world\.', init)
    assert '(state-set "nav_grid.half" "600")' in init


def _flat_host(document, nodes="square,wall_s,wall_n,wall_w,wall_e"):
    """A host on ``document`` with the flat world on, as SceneWorld names it once it has taken it
    (``scene.world.*``)."""
    keys = {"scene.world.source": "flat", "scene.world.kind": "flat",
            "scene.world.status": f"flat (flat, {nodes}): ready", "scene.world.node": nodes}  # fmt: skip
    return types.SimpleNamespace(document=str(document), get=keys.get)


@pytest.mark.parametrize("name", DOCS)
def test_what_stands_on_each_document_s_flat_square_is_its_walls(name):
    boxes = {
        node: (fp, top) for node, fp, top in _world.flat_boxes(_flat_host(Path(_host.DOCS) / name))
    }
    assert sorted(boxes) == ["wall_e", "wall_n", "wall_s", "wall_w"]
    inner, outer = 94.38, 96.8  # each wall is the square's edge band, 2.42 m (half a Humvee) wide
    want = {"wall_s": (-outer, -outer, outer, -inner), "wall_n": (-outer, inner, outer, outer),
            "wall_w": (-outer, -outer, -inner, outer), "wall_e": (inner, -outer, outer, outer)}  # fmt: skip
    for node, (fp, top) in boxes.items():
        assert np.allclose(fp, want[node], atol=1e-9) and top == pytest.approx(5.808)
        assert top >= _world.STANDS  # each one blocks SceneWorld's grid from libcvc 4.0.11


def test_what_stands_is_read_in_either_style_and_a_turned_box_is_refused(tmp_path):
    doc = tmp_path / "flat.ari"
    doc.write_text(
        "scene:\n  nodes:\n"
        "    - node: ground\n      world: flat\n      source: { box: { size: [40, 40, 1] } }\n"
        "      body: static\n"
        "    - node: block  # block style\n      world: flat\n      source:\n        box:\n"
        "          size: [4, 2, 3]\n      transform:\n        position: [10, -5, 1.5]\n"
        "      body: static\n"
        "    - { node: crate, world: flat, source: { box: { size: [2, 2, 2] } },\n"
        "        transform: { position: [0, 0, 1] }, body: { mass: 50 } }\n"
        "    - { node: turned, world: flat, source: { box: { size: [2, 2, 2] } },\n"
        "        transform: { position: [0, 0, 1], rotation: [0, 0, 45] }, body: static }\n"
    )
    boxes = _world.flat_boxes(_flat_host(doc, "ground,block,crate"))
    assert boxes == [("block", (8.0, -6.0, 12.0, -4.0), 3.0)]  # the crate moves, so it is left out
    with pytest.raises(ValueError, match="turned"):
        _world.flat_boxes(_flat_host(doc, "ground,block,turned"))


# ── headless ───────────────────────────────────────────────────────────────────────────────────


def _host_ready() -> bool:
    from grl_snam.ariadne import _cars

    return _host.HAS_HOST and _cars.HAS_CARS


needs_host = pytest.mark.skipif(
    not _host_ready(), reason="needs pycvc_gl's Python host and pycvc_gl.cars (pycvc-gl 3.7.12+)"
)


def _open(doc="live.ari", mode="headless", path=None, **flags):
    """A host on ``doc`` (or the document at ``path``), with ``flags`` as a port's command line
    gives them (``world``, ``uri``, ``set``)."""
    args = types.SimpleNamespace(mode=mode, width=320, height=240, params=None,
                                 set=flags.pop("set", []), world=flags.pop("world", None),
                                 uri=flags.pop("uri", None), data_path=None)  # fmt: skip
    host = _host.open_host(doc, "world", args, load=False)
    host.load(str(path or Path(_host.DOCS) / doc))
    _world.apply_settings(host, args, flags)
    return host


def _frames_until(host, got, timeout=30.0):
    """Run ``host``'s frames until ``got`` holds something or ``timeout`` seconds pass. The world
    comes on SceneWorld's and the dataset's own threads, so how many frames it takes depends on
    the machine: a headless frame can take well under a millisecond."""
    deadline = time.monotonic() + timeout
    while not got and time.monotonic() < deadline:
        host.step(1.0 / 60.0)
        time.sleep(0.005)


class _Spy:
    """An AriApp's grid(), recorded."""

    def __init__(self, rt):
        self.rt, self.calls = rt, []

    def grid(self, node, cell, half=0.0):
        g = self.rt.grid(node, cell, half)
        self.calls.append((node, cell, half, g is not None))
        return g

    def __getattr__(self, name):
        return getattr(self.rt, name)


@needs_host
@pytest.mark.parametrize("name,node,shape,cell", [("generated", "gen", (501, 501), 2.0),
                                                  ("flat", "square", (81, 81), 2.42)])  # fmt: skip
def test_the_grid_a_port_drives_on_is_scene_worlds(name, node, shape, cell, monkeypatch):
    import pycvc

    host = _open(world=name)
    try:
        spy = _Spy(host.runtime)
        monkeypatch.setattr(_world, "_runtime", lambda h: spy)
        w = _world.world(host)
        assert isinstance(host.runtime, pycvc.AriApp)
        assert spy.calls[-1] == (node, cell, 600.0, True)  # the document's cell and nav_grid.half
        g = host.runtime.grid(node, cell, 600.0)
        assert w.kind == name and w.occ.shape == shape == (g.rows(), g.cols())
        assert np.array_equal(w.occ, np.asarray(g.occupancy()))
        assert w.bounds == tuple(g.bounds())
        # SceneWorld's own summary of the world on agrees (the scene's cell, the whole world). On
        # the flat world, from libcvc 4.0.11 (transfix/libcvc#1547), the summary also blocks the
        # walls standing on the ground. The ground's grid, which the port drives on, leaves the
        # walls to its walled edge.
        whole = host.runtime.grid(node, 2.0)
        counts = {whole.occupied_count(), int(np.count_nonzero(_world.standing(host, whole)))}
        assert int(host.get("scene.world.grid.occupied")) in counts
        assert len(counts) == (2 if name == "flat" else 1)  # the walls block samples of their own
        assert (w.geometry is not None) == (name == "generated")
    finally:
        host.close()


@needs_host
def test_choosing_a_world_is_a_change_to_the_document(tmp_path):
    # The document's own choice: the same live.ari with another world on, and no flag.
    text = _doc("live.ari").replace("world: { source: data, cell: 2 }",
                                    "world: { source: flat, cell: 2 }")  # fmt: skip
    doc = tmp_path / "live_flat.ari"
    doc.write_text(text)
    host = _open(path=doc)
    try:
        assert _world.source(host) == "flat" and _world.world(host).kind == "flat"
        # A key the ports once read picks nothing now.
        _world.use(host, {"run.world": "generated"})
        assert _world.world(host).kind == "flat"
        # The document's key does: the world on, then a generator setting (a new world).
        _world.use(host, {"scene.world.source": "generated"})
        w7 = _world.world(host)
        assert w7.kind == "generated" and w7.info["settings"]["seed"] == "7"
        rev = host.get("scene.world.rev")
        _world.use(host, {"world.seed": "8"})
        w8 = _world.world(host)
        assert host.get("scene.world.rev") != rev and w8.info["settings"]["seed"] == "8"
        assert w8.info["stats"] != w7.info["stats"]  # SceneWorld's stats of the new world
        assert not np.array_equal(w7.occ, w8.occ)
        assert np.array_equal(w8.occ, np.asarray(host.runtime.grid("gen", 2.0, 600.0).occupancy()))
    finally:
        host.close()


@needs_host
def test_the_document_s_flat_square_is_the_cars_templates():
    """The cars template's flat world: a square 40 Humvee lengths (4.84 m) across, on a grid of
    half a length, walled at its edge."""
    host = _open(world="flat")
    try:
        w = _world.world(host)
        walled = np.zeros((81, 81), np.uint8)
        walled[0, :] = walled[-1, :] = walled[:, 0] = walled[:, -1] = 1
        assert np.array_equal(w.occ != 0, walled != 0)
        assert np.allclose(w.bounds, (-96.8, -96.8, 96.8, 96.8), atol=1e-4)  # in float32
    finally:
        host.close()


@needs_host
def test_the_flags_and_a_record_set_the_documents_world():
    host = _open(world="generated", set=["nav_grid.half=40"])
    try:
        assert host.get("scene.world.source") == "generated"
        w = _world.world(host)
        assert w.bounds == (-40.0, -40.0, 40.0, 40.0)
        assert _world.record(host)["world"] == "generated" and _world.record(host)["crop"] == "40"
        # A run log from before this (run.world, run.crop) chooses the same way.
        _world.from_record(host, {"world": "flat", "crop": "600"}, {"seed": "7"})
        assert _world.source(host) == "flat" and _world.world(host).kind == "flat"
    finally:
        host.close()


@needs_host
@pytest.mark.parametrize("name", ["generated", "flat"])
def test_what_a_drawn_host_makes_is_scene_worlds_grid(name):
    host = _open(world=name)
    try:
        _world.wait(host)
        cell, half = _world.grid_cut(host)
        for node in _world.nodes(host):
            g = host.runtime.grid(node, cell, half)
            if g is not None:
                break
        made = _world.made_grid(host, cell, half)
        assert (made.rows(), made.cols()) == (g.rows(), g.cols())
        assert np.allclose(made.bounds(), g.bounds(), atol=1e-4)  # a box node's extent is float32
        assert np.array_equal(np.asarray(made.occupancy()), np.asarray(g.occupancy()))
        assert _world.check(host) == ""
    finally:
        host.close()


needs_scene_geometry = pytest.mark.skipif(
    not _host_ready() or not _world.reads_drawn_worlds(),
    reason="needs a pycvc whose AriApp has world_geometry (libcvc after 4.0.2)",
)


@needs_scene_geometry
def test_a_generated_world_is_scene_worlds_own():
    """The plant's colliders and the terrain's height are SceneWorld's own world: nothing is
    generated in Python."""
    import pycvc

    assert not hasattr(_world, "generated")
    host = _open(world="generated")
    try:
        w = _world.world(host)
        g = host.runtime.world_geometry("gen")
        assert _world.generated_geometry(host) is not None
        made = pycvc.nav_world_grid(w.geometry, 2.0, 600.0)
        assert g is not None and np.array_equal(np.asarray(made.occupancy()), w.occ)
        assert w.z(0.0, 0.0) == g.terrain().height(0.0, 0.0)
        assert w.info["settings"]["seed"] == "7" and w.info["stats"]["buildings"] not in ("", None)
    finally:
        host.close()


@needs_host
def test_a_page_takes_its_world_in_a_frame(monkeypatch):
    """Where the port's program may not run frames (a page), when_ready hands the world over in
    the first frame it is ready, as the scrub page's view takes it."""
    host = _open(world="flat")
    try:
        monkeypatch.setattr(_world, "steps", lambda h: False)
        got = []
        assert _world.when_ready(host, got.append) is None and got == []
        _frames_until(host, got)
        assert len(got) == 1 and got[0].kind == "flat" and got[0].occ.shape == (81, 81)
    finally:
        host.close()


@needs_host
def test_a_page_says_why_its_city_did_not_come(tmp_path, monkeypatch):
    """A page's city that fails to load (a registry or a network that cannot be reached; here a
    directory that is not there) reaches the view as a RuntimeError in a frame, so the page says
    why it has no 3-D world instead of waiting for one."""
    host = _open(world="data", uri=str(tmp_path / "gone"))
    try:
        monkeypatch.setattr(_world, "steps", lambda h: False)
        got = []
        assert _world.when_ready(host, got.append) is None
        _frames_until(host, got)
        assert len(got) == 1 and isinstance(got[0], RuntimeError), got
        assert str(got[0]).startswith("the city did not load: ")
    finally:
        host.close()


@needs_host
def test_the_city_is_not_fetched_while_another_world_is_on():
    import pycvc

    host = _open(world="generated")
    try:
        _world.world(host)
        for _ in range(5):
            host.step(1.0 / 60.0)
        assert pycvc.data_status(host.app, _world.city_path(host)) in ("error", "idle", "")
    finally:
        host.close()


def _austin():
    b = _host.bundle_or_none()
    if b is None:
        pytest.skip("no Austin scene bundle (scene-austin-south)")
    return b


@needs_host
def test_austin_is_the_data_worlds_city():
    import pycvc

    host = _open(uri=str(_austin()))
    try:
        w = _world.world(host)
        g = host.runtime.grid("city", 2.0, 600.0)
        assert w.kind == "data" and np.array_equal(w.occ, np.asarray(g.occupancy()))
        assert w.geometry is not None and _world.record(host)["uri"] == str(_austin())
        # The geometry the plant collides with is the dataset SceneWorld took, and its grid is
        # made from it as SceneWorld makes it.
        made = pycvc.nav_world_grid(w.geometry, 2.0, 600.0)
        assert np.array_equal(np.asarray(made.occupancy()), w.occ)
    finally:
        host.close()


@pytest.mark.skipif(
    os.environ.get("GRL_SNAM_ARIADNE_GL", "0") in ("", "0"),
    reason="GRL_SNAM_ARIADNE_GL=1 runs the offscreen checks (needs a GL context)",
)
@needs_host
@pytest.mark.parametrize("name", ["generated", "flat"])
def test_an_offscreen_host_drives_on_scene_worlds_grid(name, monkeypatch):
    host = _open(mode="offscreen", world=name)
    try:
        if _world.reads_drawn_worlds():  # SceneWorld's grid itself: nothing is made here
            monkeypatch.setattr(_world, "made_grid", lambda *a: pytest.fail("made the grid"))
            monkeypatch.setattr(_world, "generated", lambda h: pytest.fail("generated again"))
            w = _world.world(host)
            monkeypatch.undo()
        else:
            w = _world.world(host)
        assert w.kind == name and _world.check(host) == ""  # what made_grid makes agrees too
        assert int(host.get("scene.world.grid.rows")) > 0
    finally:
        host.close()
