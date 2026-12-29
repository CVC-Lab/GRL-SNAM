"""The ports in a browser (libcvc's ariglx-web) and the Pages site that serves them.

grl_snam.ariadne._host's browser mode (the page's Host adopted, left open after run(), documents
unpacked from a zip), pages/main.py (the program the page runs) and pages/assemble.py (the site).
None of it needs a browser: the browser mode is switched on by hand. The site itself runs in
headless Chrome in pages.yml (pages/smoke.mjs).
"""

import gzip
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from grl_snam.ariadne import _host
from grl_snam.learning import history

REPO = Path(__file__).resolve().parent.parent


def _pages_module(name):
    spec = importlib.util.spec_from_file_location(f"pages_{name}", REPO / "pages" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── _host: documents on disk ───────────────────────────────────────────────────────────────────


def test_on_disk_keeps_a_directory_and_a_path_in_no_zip(tmp_path):
    assert _host.on_disk(tmp_path) == tmp_path
    assert _host.on_disk(tmp_path / "nope") == tmp_path / "nope"
    assert _host.DOCS.is_dir() and (_host.DOCS / "learn.ari").is_file()


def test_on_disk_unpacks_a_directory_inside_a_zip_once(tmp_path):
    z = tmp_path / "python312.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("pycvc_gl/cars_panels.ari", "units: {}\n")
        f.writestr("pycvc_gl/cars.py", "x = 1\n")
        f.writestr("pycvc_gl/sub/more.ari", "root: []\n")
        f.writestr("other/elsewhere.ari", "root: []\n")
    d = _host.on_disk(z / "pycvc_gl")
    assert d.is_dir() and not str(d).startswith(str(z))
    assert (d / "cars_panels.ari").read_text() == "units: {}\n"
    assert (d / "sub" / "more.ari").is_file()
    assert not (d / "cars.py").exists()  # the loader reads documents, not the package's code
    assert not (d.parent / "other").exists()
    assert _host.on_disk(str(z / "pycvc_gl")) == d  # once


# ── _host: the browser mode ────────────────────────────────────────────────────────────────────


class _FakeHost:
    def __init__(self, embedded):
        self.embedded, self.mode, self.closed, self.runs = embedded, "window", False, []

    def run(self, **kw):
        self.runs.append(kw)
        return 0

    def snapshot(self, path):
        pass

    def exit_code(self):
        return 0

    def close(self):
        self.closed = True


def test_finish_leaves_the_pages_host_open(monkeypatch):
    args = SimpleNamespace(frames=0, png="")
    monkeypatch.setattr(_host, "BROWSER", True)
    h = _FakeHost(embedded=True)
    assert _host.finish(h, args) == 0
    assert not h.closed and h.runs == [{}]  # host.run(): the page runs the frames
    monkeypatch.setattr(_host, "BROWSER", False)
    h = _FakeHost(embedded=False)
    assert _host.finish(h, args) == 0
    assert h.closed and h.runs == [{"fps": 30, "frames": None}]  # as before


def test_parse_adopts_the_pages_host_in_a_browser(monkeypatch):
    pytest.importorskip("pycvc_gl.ariadne", reason="pycvc_gl has no Python host (libcvc 3.7.9+)")
    assert _host.parse(["x"], lambda p: p.add_argument("hist")).mode == "window"
    monkeypatch.setattr(_host, "BROWSER", True)
    ns = _host.parse(["x"], lambda p: p.add_argument("hist"))
    assert ns.mode == "embedded" and ns.hist == "x"
    assert _host.parse(["--headless", "x"], lambda p: p.add_argument("hist")).mode == "headless"


# ── the site ───────────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The site, assembled around a stand-in for ariglx-web."""
    assemble = _pages_module("assemble")
    root = tmp_path_factory.mktemp("pages")
    host = root / "ariglx-web"
    host.mkdir()
    for name in assemble.HOST_FILES:
        (host / name).write_text(f"stand-in {name}\n")
    out = root / "_site"
    assert assemble.main(["--host", str(host), "--out", str(out)]) == 0
    return out


def test_the_site_has_the_landing_page_and_learn(site):
    assert (site / "index.html").is_file() and (site / "style.css").is_file()
    # No scrub page (no --scrub): no card for it, no picture; nor for Austin's (--scrub-austin).
    html = (site / "index.html").read_text()
    assert 'href="scrub/"' not in html and 'href="scrub-austin/"' not in html
    assert not (site / "scrub").exists() and not (site / "img" / "scrub.jpg").exists()
    assert not (site / "img" / "scrub-austin.jpg").exists()
    assert (site / "img" / "curves.png").is_file() and (site / ".nojekyll").is_file()
    learn = site / "learn"
    for name in ("index.html", "ariglx.wasm", "python312.zip", "main.py", "grl_snam_web.zip"):
        assert (learn / name).is_file(), name


def test_learns_config_preloads_what_its_args_name(site):
    learn = site / "learn"
    config = json.loads((learn / "ariadne.config.json").read_text())
    assert config["src"] == "main.py" and config["src_param"] is False
    assert config["args"][0] == "learn"
    hists = [a for a in config["args"] if a.endswith(".history.jsonl.gz")]
    assert len(hists) == 5
    assert set(config["preload"]) == {"grl_snam_web.zip", *hists}
    for f in config["preload"]:
        assert (learn / f).is_file(), f
    # Shipped still gzipped, byte for byte, and learn's reader reads them as they are.
    retrain = REPO / "docs" / "learning-validation" / "retrain"
    assert (learn / hists[0]).read_bytes() == (retrain / Path(hists[0]).name).read_bytes()
    runs = history.load(learn / hists[0])
    assert runs[0].schema == "grl_snam.coef_train_history/v1"


def test_the_package_zip_holds_grl_snam_and_its_documents(site):
    with zipfile.ZipFile(site / "learn" / "grl_snam_web.zip") as z:
        names = set(z.namelist())
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in z.infolist())
    assert {"grl_snam/__init__.py", "grl_snam/ariadne/learn.py",
            "grl_snam/ariadne/docs/learn.ari", "grl_snam/learning/history.py"} <= names  # fmt: skip
    assert not any("__pycache__" in n for n in names)


def test_assemble_refuses_an_arms_table_learn_cannot_read(tmp_path, site):
    assemble = _pages_module("assemble")
    with pytest.raises(SystemExit, match="not an arms table"):
        assemble.main(["--host", str(site / "learn"), "--out", str(tmp_path / "s"),
                       "--arms", str(REPO / "docs/learning-validation/arms.json")])  # fmt: skip


def test_main_unpacks_the_package_and_runs_a_port(site, tmp_path):
    page = tmp_path / "learn"
    page.mkdir()
    for name in ("main.py", "grl_snam_web.zip"):
        (page / name).write_bytes((site / "learn" / name).read_bytes())
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-s", str(page / "main.py"), "--list"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=120)  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert "learn" in r.stdout and "grl-snam: --list: started in" in r.stderr
    assert (page / "grl_snam" / "ariadne" / "docs" / "learn.ari").is_file()


def test_the_learn_page_alone_with_histories_of_your_choice(tmp_path, site):
    assemble = _pages_module("assemble")
    plain = tmp_path / "runs" / "a.history.jsonl"
    plain.parent.mkdir()
    seed0 = site / "learn" / "data" / "seed0.history.jsonl.gz"
    plain.write_bytes(gzip.decompress(seed0.read_bytes()))
    gz = REPO / "docs/learning-validation/retrain/seed1.history.jsonl.gz"
    out = tmp_path / "other" / "learn"
    host = site / "learn"
    assert assemble.main(["--host", str(host), "--out", str(out), "--learn-only",
                          "--histories", str(plain), str(gz)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"] == ["learn", "data/a.history.jsonl", "data/seed1.history.jsonl.gz"]
    assert all((out / f).is_file() for f in config["preload"])
    assert (out / "index.html").is_file() and not (out / "learn").exists()
    assert not (out.parent / "index.html").exists() and not (out / "style.css").exists()
    with pytest.raises(SystemExit, match="share a name"):
        assemble.main(["--host", str(host), "--out", str(tmp_path / "x"), "--learn-only",
                       "--histories", str(gz), str(gz)])  # fmt: skip
    zipped = tmp_path / "zipped" / "a.history.jsonl.gz"  # the same run label as plain's
    zipped.parent.mkdir()
    zipped.write_bytes(gzip.compress(plain.read_bytes()))
    with pytest.raises(SystemExit, match="share a name"):
        assemble.main(["--host", str(host), "--out", str(tmp_path / "y"), "--learn-only",
                       "--histories", str(plain), str(zipped)])  # fmt: skip


def _scrub_report(root: Path, name: str = "seed7", set_name: str | None = None) -> Path:
    """A scrub report (grl_snam.scrub/v1) whose history and two run logs are elsewhere, named by
    absolute paths, as `grl-snam ariadne scrub --report` writes it."""
    runs = root / "deployed"
    runs.mkdir(parents=True)
    hist = runs / f"{name}.history.jsonl.gz"
    hist.write_bytes(
        (REPO / "docs/learning-validation/retrain/seed0.history.jsonl.gz").read_bytes()
    )
    cks = []
    for step in (0, 100):
        log = runs / f"{step:016x}-abcd.npz"
        log.write_bytes(b"stand-in run log")
        cks.append({"step": step, "blob": f"/somewhere/coef_sdf.step{step:06d}.pt",
                    "cache": str(log), "metrics": {"path_m": 1.0 + step}})  # fmt: skip
    report = root / f"{name}.scrub.json"
    rep = {"schema": "grl_snam.scrub/v1", "history": str(hist), "run": -1,
           "scenario": {"run": {"world": "generated"}}, "checkpoints": cks}  # fmt: skip
    if set_name is not None:
        rep["set"] = set_name
    report.write_text(json.dumps(rep))
    return report


def _bundle(path: Path):
    """A run's bundle: its report and the names inside."""
    with zipfile.ZipFile(path) as z:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
        return json.loads(z.read("scrub.json")), sorted(z.namelist())


def test_the_scrub_page_carries_its_runs_beside_it(tmp_path, site):
    """--scrub-only --scrub-reports: a bundle per run, data/<run>.scrub.zip, with its report (its
    paths made the names inside), its history and its run logs; the page's config views them."""
    assemble = _pages_module("assemble")
    reports = [_scrub_report(tmp_path / "a", "seed7"), _scrub_report(tmp_path / "b", "seed8")]
    out = tmp_path / "other" / "scrub"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--scrub-only",
                          "--scrub-reports", *map(str, reports)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"][:4] == ["scrub", "--view", "data/seed7.scrub.zip",
                                  "data/seed8.scrub.zip"]  # fmt: skip
    assert config["args"][4:] == assemble.SCRUB_VIEW
    # The Humvee's model ships when --python's prefix (here this Python's) has vehicle-humvee.
    model = Path(sys.executable).resolve().parent.parent / assemble.VEHICLE_MODEL
    assert config["preload"] == ["grl_snam_web.zip", "data/seed7.scrub.zip", "data/seed8.scrub.zip",
                                 *([assemble.VEHICLE_MODEL] if model.is_file() else [])]  # fmt: skip
    assert all((out / f).is_file() for f in config["preload"])
    rep, names = _bundle(out / "data/seed7.scrub.zip")
    assert names == sorted(["scrub.json", "seed7.history.jsonl.gz",
                            *(f"{s:016x}-abcd.npz" for s in (0, 100))])  # fmt: skip
    assert rep["history"] == "seed7.history.jsonl.gz"
    assert [c["cache"] for c in rep["checkpoints"]] == [f"{s:016x}-abcd.npz" for s in (0, 100)]
    assert rep["checkpoints"][1]["blob"] == "coef_sdf.step000100.pt"  # no machine's paths
    assert (out / "main.py").is_file() and not (out / "learn").exists()


def _coph_run(path):
    """A stand-in run file: an .npz with a meta array, all assemble.py looks for."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez_compressed(f, meta=np.frombuffer(b"{}", np.uint8))
    return path


def test_the_coph_page_plays_back_a_run_file_per_demo(tmp_path, site):
    """--coph-only --coph-runs: data/<demo>.coph.npz each, opening on crossing's walkthrough;
    the page's ?demo= picks the demo (url_env), only among the demos it has."""
    assemble = _pages_module("assemble")
    runs = [_coph_run(tmp_path / "r" / f"{d}.coph.npz") for d in ("hazard", "crossing")]
    out = tmp_path / "other" / "coph" / "live"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--coph-only",
                          "--coph-runs", *map(str, runs)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"] == ["coph", "crossing", "--from", "data/{demo}.coph.npz", "--tour"]
    assert config["url_env"] == {"demo": {"env": "GRL_SNAM_COPH_DEMO",
                                          "match": "^(crossing|hazard)$"}}  # fmt: skip
    assert config["preload"] == ["grl_snam_web.zip", "data/crossing.coph.npz",
                                 "data/hazard.coph.npz"]  # fmt: skip
    assert not (out / assemble.VEHICLE_MODEL).exists()  # round robots: no vehicle model
    assert all((out / f).is_file() for f in config["preload"])
    from grl_snam.ariadne import coph

    assert assemble.COPH_ENV == coph.PAGE_DEMO
    # One demo: the page opens on it, and ?demo= can name only it.
    one = tmp_path / "one"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(one), "--coph-only",
                          "--coph-runs", str(runs[0])]) == 0  # fmt: skip
    config = json.loads((one / "ariadne.config.json").read_text())
    assert config["args"][1] == "hazard" and config["url_env"]["demo"]["match"] == "^(hazard)$"


def test_the_coph_page_carries_demo_2c(tmp_path, site):
    """With coverage's run file too, the page has all three demos; ?demo=coverage picks 2c."""
    assemble = _pages_module("assemble")
    runs = [_coph_run(tmp_path / "r" / f"{d}.coph.npz") for d in ("coverage", "hazard", "crossing")]
    out = tmp_path / "three"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--coph-only",
                          "--coph-runs", *map(str, runs)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"][1] == "crossing"  # still opens on crossing
    assert config["url_env"]["demo"]["match"] == "^(crossing|hazard|coverage)$"
    assert config["preload"][1:4] == ["data/crossing.coph.npz", "data/hazard.coph.npz",
                                      "data/coverage.coph.npz"]  # fmt: skip


def test_the_coph_page_carries_the_hazard_demo_across_episodes(tmp_path, site):
    """episodes.coph.npz is a demo of the page's own, last; ?demo=episodes picks it, and the
    viewer reads the page's choice as a demo it plays."""
    assemble = _pages_module("assemble")
    names = ("episodes", "coverage", "hazard", "crossing")
    runs = [_coph_run(tmp_path / "r" / f"{d}.coph.npz") for d in names]
    out = tmp_path / "four"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--coph-only",
                          "--coph-runs", *map(str, runs)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"][1] == "crossing"
    assert config["url_env"]["demo"]["match"] == "^(crossing|hazard|coverage|episodes)$"
    assert config["preload"][-1] == "data/episodes.coph.npz"
    from grl_snam.ariadne import coph

    assert set(assemble.COPH_DEMOS) == set(coph.DEMO_NAMES)


def test_the_site_with_the_coph_page_and_without(tmp_path, site):
    """--coph puts the page inside the poster (coph/live/), which links to it; without the page
    the poster's links to it are gone."""
    assemble = _pages_module("assemble")
    assert 'href="live/?demo=crossing"' not in (site / "coph" / "index.html").read_text()
    assert 'href="live/?demo=coverage"' not in (site / "coph" / "index.html").read_text()
    assert 'href="live/?demo=episodes"' not in (site / "coph" / "index.html").read_text()
    assert 'href="live/?demo=sites"' not in (site / "coph" / "index.html").read_text()
    assert "coph-live" not in (site / "coph" / "index.html").read_text()  # both blocks go
    runs = [_coph_run(tmp_path / "r" / f"{d}.coph.npz") for d in ("crossing", "hazard")]
    out = tmp_path / "_site"
    host = site / "learn"
    assert assemble.main(["--host", str(host), "--out", str(out), "--coph",
                          "--coph-runs", *map(str, runs)]) == 0  # fmt: skip
    poster = (out / "coph" / "index.html").read_text()
    assert 'href="live/?demo=crossing"' in poster and 'href="live/?demo=hazard"' in poster
    assert 'href="live/?demo=coverage"' in poster and 'src="coverage.mp4"' in poster
    assert 'href="live/?demo=episodes"' in poster and 'href="live/?demo=sites"' in poster
    assert (out / "coph" / "live" / "data" / "hazard.coph.npz").is_file()
    assert (out / "coph" / "walkthrough.mp4").is_file()  # the poster as it is, beside the page


def test_assemble_refuses_what_the_coph_page_cannot_show(tmp_path, site):
    assemble = _pages_module("assemble")
    host = str(site / "learn")
    other = _coph_run(tmp_path / "maze.coph.npz")
    with pytest.raises(SystemExit, match="named <demo>.coph.npz"):
        assemble.main(["--host", host, "--out", str(tmp_path / "o"), "--coph-only",
                       "--coph-runs", str(other)])  # fmt: skip
    plain = tmp_path / "crossing.coph.npz"
    with zipfile.ZipFile(plain, "w") as z:
        z.writestr("x.npy", b"")
    with pytest.raises(SystemExit, match="not a run file"):
        assemble.main(["--host", host, "--out", str(tmp_path / "o"), "--coph-only",
                       "--coph-runs", str(plain)])  # fmt: skip
    with pytest.raises(SystemExit, match="one of --learn-only"):
        assemble.main(["--host", host, "--out", str(tmp_path / "o"), "--coph-only",
                       "--learn-only"])  # fmt: skip


def _libcvc_demo(tmp_path):
    """A stand-in libcvc checkout: the crossing demo's two files, all --coph-native copies."""
    root = tmp_path / "libcvc"
    for rel in ("examples/ariadne/python/coph.py", "examples/ariadne/python/coph.ari"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"stand-in {rel}\n")
    return root


def test_the_coph_native_arm_runs_libcvcs_crossing_demo(tmp_path, site):
    """--coph-native-only: ariglx-web running pages/coph_native.py, libcvc's coph.py and coph.ari
    preloaded beside it. No grl_snam, no run file: the demo is computed in the page."""
    assemble = _pages_module("assemble")
    out = tmp_path / "other" / "coph" / "native"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--coph-native-only",
                          "--coph-native", str(_libcvc_demo(tmp_path))]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["src"] == "coph_native.py" and config["src_param"] is False
    assert config["preload"] == ["coph.py", "coph.ari"] and "args" not in config
    for name in ("coph_native.py", *config["preload"], *assemble.HOST_FILES):
        assert (out / name).is_file(), name
    assert not (out / "grl_snam_web.zip").exists() and not (out / "main.py").exists()


def test_the_poster_links_the_native_arm_only_with_it(tmp_path, site):
    """--coph-native puts the page at coph/native/ and the poster's link to it in place of its
    marker. The poster as the repository has it, which another site serves as it is, links to no
    native page, so that site has nothing to cut."""
    assemble = _pages_module("assemble")
    assert 'href="native/"' not in (site / "coph" / "index.html").read_text(encoding="utf-8")
    source = (assemble.SITE_SRC / "coph" / "index.html").read_text(encoding="utf-8")
    assert 'href="native/"' not in source
    out = tmp_path / "_site"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--coph-native",
                          str(_libcvc_demo(tmp_path))]) == 0  # fmt: skip
    poster = (out / "coph" / "index.html").read_text(encoding="utf-8")
    assert 'href="native/"' in poster and assemble.COPH_NATIVE_MARK not in poster
    # The snippet, with its explainer (π₀, ×, −), is in the poster as it is, whatever the
    # platform's default encoding.
    assert assemble.COPH_NATIVE_LINK.read_text(encoding="utf-8") in poster
    assert (out / "coph" / "native" / "coph.py").is_file()
    assert "coph-live" not in poster  # no coph/live/ here: its links are cut, as before


def test_assemble_refuses_a_native_arm_without_libcvcs_demo(tmp_path, site):
    assemble = _pages_module("assemble")
    host = str(site / "learn")
    with pytest.raises(SystemExit, match="libcvc 4.0.10 or later"):
        assemble.main(["--host", host, "--out", str(tmp_path / "o"), "--coph-native-only",
                       "--coph-native", str(tmp_path / "no-libcvc")])  # fmt: skip
    with pytest.raises(SystemExit, match="takes its files from --coph-native"):
        assemble.main(["--host", host, "--out", str(tmp_path / "o"), "--coph-native-only"])


def test_coph_native_adopts_the_pages_host_and_reports(tmp_path, monkeypatch, capsys):
    """pages/coph_native.py runs coph.main with the Host's mode left to the default, which adopts
    the page's host: pycvc.ari.main_args says "window" when no flag is given, and only the default
    adopts a scripting host. Then it reports from the page's frames: running, and every 150 frames
    the time and the packets, which pages/smoke.mjs reads."""
    import types

    seen = {}
    coph = types.ModuleType("coph")
    coph.main_args = lambda argv=None: SimpleNamespace(mode="window", frames=0, rest=[])

    def main(argv):
        seen["mode"] = coph.main_args(argv).mode
        return 0

    coph.main = main
    hooks = []
    state = {"stats.time": "18.0", "stats.packets": "12 sent, 12 delivered (12 accepted)",
             "stats.status": "crossing"}  # fmt: skip
    host = SimpleNamespace(on_frame=hooks.append, get=lambda k, d=None: state.get(k, d))
    pycvc = types.ModuleType("pycvc")
    ari = types.ModuleType("pycvc.ari")
    ari.current_host = lambda: host
    pycvc.ari = ari
    monkeypatch.setitem(sys.modules, "coph", coph)
    monkeypatch.setitem(sys.modules, "pycvc", pycvc)
    monkeypatch.setitem(sys.modules, "pycvc.ari", ari)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    native = _pages_module("coph_native")
    assert native.main([]) == 0
    assert seen["mode"] is None and len(hooks) == 1
    for _ in range(native.REPORT_EVERY):
        hooks[0](1 / 30)
    err = capsys.readouterr().err
    assert "grl-snam: coph-native: started in" in err and "grl-snam: coph-native: running" in err
    assert ("grl-snam: coph-native: t = 18.0 s, packets 12 sent, 12 delivered (12 accepted); "
            "crossing") in err  # fmt: skip


def test_the_site_with_the_scrub_page(tmp_path, site):
    assemble = _pages_module("assemble")
    out = tmp_path / "_site"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--scrub",
                          "--scrub-reports", str(_scrub_report(tmp_path))]) == 0  # fmt: skip
    assert (out / "learn" / "ariadne.config.json").is_file()
    assert (out / "scrub" / "data" / "seed7.scrub.zip").is_file()
    html = (out / "index.html").read_text()
    assert 'href="scrub/"' in html and (out / "img" / "scrub.jpg").is_file()
    # Austin's page is another flag's (--scrub-austin): its card goes, the scrub page's stays.
    assert 'href="scrub-austin/"' not in html and not (out / "scrub-austin").exists()
    assert not (out / "img" / "scrub-austin.jpg").exists() and "<!-- /scrub -->" in html
    config = json.loads((out / "scrub" / "ariadne.config.json").read_text())
    assert config["title"] == assemble.SCRUB_TITLE


def test_a_page_of_runs_deployed_in_austin_says_so(tmp_path, site):
    """A scrub page whose runs were deployed in Austin (--scrub-only on reports of the data world,
    as the Austin page alone) is titled for it."""
    assemble = _pages_module("assemble")
    report = _scrub_report(tmp_path)
    rep = json.loads(report.read_text())
    city = "cvcpkg://cy-pca/scene-austin-south-small"
    rep["scenario"] = {
        "run": {"world": "data", "uri": city},
        "world": {"source": "data", "canonical": f"{city}@1.0.0+cvc.2"},
    }
    report.write_text(json.dumps(rep))
    out = tmp_path / "scrub-austin"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--scrub-only",
                          "--scrub-reports", str(report)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["title"] == assemble.SCRUB_AUSTIN_TITLE


def test_assemble_refuses_what_the_scrub_page_cannot_show(tmp_path, site):
    assemble = _pages_module("assemble")
    host = str(site / "learn")
    with pytest.raises(SystemExit, match="one of --learn-only"):
        assemble.main(
            ["--host", host, "--out", str(tmp_path / "x"), "--learn-only", "--scrub-only"]
        )
    with pytest.raises(SystemExit, match="not a scrub report"):
        assemble.main(["--host", host, "--out", str(tmp_path / "y"), "--scrub-only",
                       "--scrub-reports", str(REPO / "docs/learning-validation/arms.json")])  # fmt: skip
    report = _scrub_report(tmp_path / "z")
    next((tmp_path / "z" / "deployed").glob("*.npz")).unlink()
    with pytest.raises(SystemExit, match="run log is not there"):
        assemble.main(["--host", host, "--out", str(tmp_path / "w"), "--scrub-only",
                       "--scrub-reports", str(report)])  # fmt: skip
    with pytest.raises(SystemExit, match="no saved policies"):
        assemble.main(["--host", host, "--out", str(tmp_path / "v"), "--scrub-only",
                       "--checkpoints", str(tmp_path / "none")])  # fmt: skip
    # Austin's page is added to the whole site, its runs deployed: --scrub-only --scrub-world
    # data writes it alone.
    for flags in (["--scrub-only"], ["--scrub", "--scrub-reports", str(report)], []):
        with pytest.raises(SystemExit, match="--scrub-austin adds a page to the whole site"):
            assemble.main(["--host", host, "--out", str(tmp_path / "u"), "--scrub-austin", *flags])


def test_the_scrub_page_finds_the_checkpoints_package_beside_its_python(tmp_path):
    """--checkpoints defaults to grl-snam-learning-checkpoints' retrain/ in --python's prefix."""
    assemble = _pages_module("assemble")
    python = tmp_path / "prefix" / "bin" / "python3.12"
    python.parent.mkdir(parents=True)
    python.write_text("")
    with pytest.raises(SystemExit, match="cvcpkg install grl-snam-learning-checkpoints"):
        assemble.default_checkpoints(str(python))
    root = tmp_path / "prefix" / "share" / "grl-snam-learning-checkpoints"
    root.mkdir(parents=True)
    assert assemble.default_checkpoints(str(python)) == root


def test_the_scrub_page_carries_several_data_sets(tmp_path, site):
    """Runs of the same name in two data sets: data/<set>/<run>.scrub.zip, viewed together."""
    assemble = _pages_module("assemble")
    reports = [_scrub_report(tmp_path / "a", "seed7", "retrain"),
               _scrub_report(tmp_path / "b", "seed7", "fixed/retrain")]  # fmt: skip
    out = tmp_path / "scrub"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--scrub-only",
                          "--scrub-reports", *map(str, reports)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"][1:4] == ["--view", "data/retrain/seed7.scrub.zip",
                                   "data/fixed/retrain/seed7.scrub.zip"]  # fmt: skip
    assert all((out / f).is_file() for f in config["preload"])
    assert _bundle(out / "data/fixed/retrain/seed7.scrub.zip")[0]["set"] == "fixed/retrain"
    with pytest.raises(SystemExit, match="two scrub reports are of run retrain/seed7"):
        assemble.main(["--host", str(site / "learn"), "--out", str(tmp_path / "x"),
                       "--scrub-only", "--scrub-reports", str(reports[0]), str(reports[0])])  # fmt: skip


def test_the_scrub_page_carries_several_plants(tmp_path, site):
    """Runs deployed on two plants: data/<plant>/<set>/<run>.scrub.zip, the first report's first."""
    assemble = _pages_module("assemble")
    reports = []
    for plant in ("humvee", "kinematic"):
        r = _scrub_report(tmp_path / plant, "seed7", "retrain")
        rep = json.loads(r.read_text())
        rep["scenario"]["plant"] = plant
        r.write_text(json.dumps(rep))
        reports.append(r)
    out = tmp_path / "scrub"
    assert assemble.main(["--host", str(site / "learn"), "--out", str(out), "--scrub-only",
                          "--scrub-reports", *map(str, reports)]) == 0  # fmt: skip
    config = json.loads((out / "ariadne.config.json").read_text())
    assert config["args"][1:4] == ["--view", "data/humvee/retrain/seed7.scrub.zip",
                                   "data/kinematic/retrain/seed7.scrub.zip"]  # fmt: skip
    assert _bundle(out / "data/kinematic/retrain/seed7.scrub.zip")[0]["scenario"]["plant"] == (
        "kinematic"
    )
    assert assemble.SCRUB_PLANTS[0] == "humvee"  # the page opens on the plant that has walls


def test_the_learning_checks_data_sets(tmp_path):
    assemble = _pages_module("assemble")
    assert [h.name for h in assemble.set_histories("fixed/retrain")] == [
        f"seed{s}.history.jsonl.gz" for s in range(5)
    ]
    for bad in ("../retrain", "/tmp", "none"):
        with pytest.raises(SystemExit):
            assemble.set_histories(bad)


def test_the_scrub_page_refuses_runs_deployed_on_another_libcvc(tmp_path, site):
    """--expect-libcvc: the page draws libcvc's generated world with its own libcvc, so runs
    deployed on another (or on one the report does not name) are refused."""
    assemble = _pages_module("assemble")
    report = _scrub_report(tmp_path / "a")
    rep = json.loads(report.read_text())
    rep["provenance"] = {"libcvc": "4.0.0"}
    report.write_text(json.dumps(rep))
    args = ["--host", str(site / "learn"), "--scrub-only", "--scrub-reports", str(report)]
    assert assemble.main([*args, "--out", str(tmp_path / "ok"), "--expect-libcvc", "v4.0.0"]) == 0
    with pytest.raises(SystemExit, match=r"the page's libcvc is 3\.7\.13, but runs were deployed"):
        assemble.main([*args, "--out", str(tmp_path / "no"), "--expect-libcvc", "3.7.13"])
    other = _scrub_report(tmp_path / "b", "seed8")  # names no libcvc
    with pytest.raises(SystemExit, match="unknown"):
        assemble.main(["--host", str(site / "learn"), "--scrub-only", "--out", str(tmp_path / "x"),
                       "--scrub-reports", str(other), "--expect-libcvc", "4.0.0"])  # fmt: skip
