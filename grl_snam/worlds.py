"""Worlds named by id: training and scoring on libcvc's generated worlds, held out by world.

libcvc names a generated world by the SHA-256 of its spec, the JSON that says what to build (the
generator, its output version, every parameter, the seed and the inputs by content), and proves a
world was built right by its digest, a SHA-256 over the built world's layers. A family is a base
spec, ranged parameters and a seed range, and member ``i`` is a world spec computed from it; a
split says which worlds play which role (train, validation, test). libcvc's
``docs/roadmap/WORLD_IDENTITY.md`` (sections 2, 7 and 8) is the design. This module reads them for
``grl-snam train --worlds`` and ``grl-snam arms-eval --worlds``:

- **A role's worlds** (:meth:`Split.role`): the role's world ids in the split's order, each with
  what makes it. A family member's spec is computed from its family's file (``cvc.world_family/1``:
  ``--family``, or a file beside the split whose id is one the split needs); a world listed by id
  needs its spec from a registry (``worlds.jsonl``, one spec a line: ``cvc terrain family F.json
  --range A..B --specs`` writes one; ``--registry``, or ``worlds.jsonl`` beside the split). A
  listed world is a family's member when that family's member at its seed has its id, so
  worlds from a second family are known by their family. A sealed role is opened from its
  sealed store (:func:`open_sealed`), once per campaign, and its manifest may carry each world's
  pairs.
- **A data world** (:func:`data_world`): a city bundle on this machine (Austin South), recorded by
  its content hash (libcvc's ``city_bundle_hash``), scored on its ``nav_sdf.npz``. It is for a
  sealed real-world test, never a training world.
- **A world's scene** (:class:`WorldScenes`): the world made from its spec
  (``pycvc.generate_world_from_spec``), the navigator's grid of it (``pycvc.nav_world_grid``:
  ``cell_m`` samples over its terrain, the edge walled) and the navigation SDF of that grid in the
  sim frame, :data:`grl_snam.tools.sdf_eval.SIM_METRES_PER_UNIT` metres a unit, so the world keeps
  its size in metres. Each is built once and kept by its id, in memory (the last ``keep``) and,
  with a ``cache`` directory, on disk; a cached world's digest is the one recorded when it was
  made, and a world made again must have it.
- **Pairs** (:func:`world_pairs`): a start from the free samples inside the world's working region
  (:data:`EDGE_M` inside its edge) and a goal ``pair_m`` metres away in free space, drawn from
  ``(seed, world id)``: one world's pairs are the same in every split and run.

Everything that makes a world needs a pycvc with the world identity (libcvc's WI1 and WI4;
:func:`available`). Without one, only :func:`available` and the readers of what others recorded
(:func:`short`, :func:`unit_world`) work.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

#: The working region of a generated world: this many metres inside the edge of its grid (the
#: edge is walled; the barrier band is 7 m).
EDGE_M = 50.0
#: A pair's start-to-goal distance, metres: Austin's held-out legs (1-2 units of its 300 m npz).
PAIR_M = (300.0, 600.0)
#: Within this many metres of the goal is arrival (Austin's 0.05 units).
REACH_M = 15.0
#: The navigator's grid's sample spacing, metres (Austin's nav_sdf.npz: 512 samples over 3 km).
CELL_M = 2.0
#: How a unit of an arms table names its world: ``<short id>:<k>``.
UNIT_SEP = ":"


def pycvc_module():
    import pycvc

    return pycvc


def available() -> bool:
    """Whether this pycvc has the world identity: specs and ids (libcvc's WI1) and families and
    splits (WI4)."""
    try:
        pycvc = pycvc_module()
    except ImportError:
        return False
    need = ("world_spec", "world_id", "generate_world_from_spec", "world_split_members",
            "world_family_member", "nav_world_grid")  # fmt: skip
    return all(hasattr(pycvc, n) for n in need)


def require() -> None:
    if not available():
        raise RuntimeError(
            "worlds by id need a pycvc with libcvc's world identity (world_spec, families and "
            "splits: a libcvc release with WORLD_IDENTITY WI1 and WI4)"
        )


def short(world_id) -> str:
    """A world's display form: the first 12 characters of its id (a list of ids: each, joined)."""
    if isinstance(world_id, (list, tuple)):
        return "+".join(short(w) for w in world_id)
    return str(world_id)[:12]


def unit_world(unit: str) -> str:
    """The short id of the world an arms table's unit (``<short id>:<k>``) was scored on."""
    return str(unit).partition(UNIT_SEP)[0]


# --------------------------------------------------------------------------- worlds and roles


@dataclass(frozen=True)
class World:
    """One world: its id, and what makes it. ``spec`` is its ``cvc.world_spec/1`` text (``None``
    for a family member until it is asked for, :meth:`Split.spec`); ``family`` its family's id and
    ``index`` its member index there (``""``/``None`` outside a family); a data world has
    ``kind`` ``"data"`` and its bundle's ``path``."""

    id: str
    family: str = ""
    index: int | None = None
    spec: str | None = None
    kind: str = "generated"
    path: str = ""

    @property
    def short(self) -> str:
        return short(self.id)

    def record(self) -> dict:
        d = {"id": self.id, "family": self.family, "kind": self.kind}
        if self.index is not None:
            d["index"] = self.index
        if self.path:
            d["path"] = self.path
        return d


@dataclass
class RoleWorlds:
    """A split's role: its worlds in the split's order, and where they came from. ``payloads``
    holds a sealed manifest's per-world payload (its pairs), by id."""

    split: str
    family: str
    role: str
    worlds: list[World]
    source: str = ""
    sealed: str = ""
    payloads: dict = field(default_factory=dict)

    @property
    def ids(self) -> list[str]:
        return [w.id for w in self.worlds]

    def record(self, ids=None) -> dict:
        """What a history header and a checkpoint keep of the role: the family id, the split id,
        the role, how many worlds it has, and the ids (``ids``: the ones used, default all)."""
        d = {"family": self.family, "split": self.split, "role": self.role,
             "count": len(self.worlds), "ids": list(self.ids if ids is None else ids)}  # fmt: skip
        if self.sealed:
            d["sealed"] = self.sealed
        if self.source:
            d["source"] = self.source
        return d


def _read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_registry(paths) -> dict[str, str]:
    """``{world id: spec text}`` from registry files (one ``cvc.world_spec/1`` a line), each
    spec's id computed here, so a line is never taken on its word."""
    pycvc = pycvc_module()
    out: dict[str, str] = {}
    for p in paths:
        for n, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                out[pycvc.world_id(line)] = line
            except (ValueError, RuntimeError) as e:
                raise ValueError(f"{p}:{n}: not a world spec ({e})") from e
    return out


class Split:
    """A ``cvc.world_split/1`` file, its families and its registry (see the module docstring)."""

    def __init__(self, path, *, families=(), registry=()):
        require()
        pycvc = pycvc_module()
        self.path = str(path)
        self.text = Path(path).read_text(encoding="utf-8")
        self.id = pycvc.world_split_id(self.text)
        self.canonical = json.loads(pycvc.world_split_canonical(self.text))
        self.family_id = str(self.canonical.get("family") or "")
        here = Path(path).resolve().parent
        found = [Path(f) for f in families]
        for f in sorted(here.glob("*.json")):
            if f.resolve() == Path(path).resolve() or f in found:
                continue
            try:
                if _read_json(f).get("format") == "cvc.world_family/1":
                    found.append(f)
            except (OSError, ValueError):
                continue
        #: ``{family id: family text}``: the families given and those beside the split.
        self.families: dict[str, str] = {}
        for f in found:
            text = Path(f).read_text(encoding="utf-8")
            self.families.setdefault(pycvc.world_family_id(text), text)
        regs = list(registry)
        if not regs and (here / "worlds.jsonl").is_file():
            regs = [here / "worlds.jsonl"]
        #: ``{world id: spec text}``, from the registry files.
        self.registry = read_registry(regs)
        self._seeds = {fid: pycvc.world_family_seeds(t) for fid, t in self.families.items()}
        if self.family_id and self.family_id not in self.families:
            fam = short(self.family_id)
            raise ValueError(f"{path}: its family {fam} is not here: pass --family FAMILY.json")
        if self.family_id:
            pycvc.world_split_check(self.text, self.families[self.family_id])

    @property
    def roles(self) -> list[str]:
        return sorted(self.canonical.get("roles", {}))

    def sealed_digest(self, role: str) -> str:
        """The manifest digest a sealed role names, else ``""``."""
        r = self.canonical.get("roles", {}).get(role)
        return r[len("sealed:") :] if isinstance(r, str) and r.startswith("sealed:") else ""

    def role(self, role: str) -> RoleWorlds:
        """The role's worlds (a sealed role: :func:`open_sealed` it)."""
        pycvc = pycvc_module()
        entries = self.canonical.get("roles", {}).get(role)
        if entries is None:
            raise ValueError(f"the split has no role {role!r} (roles: {', '.join(self.roles)})")
        if self.sealed_digest(role):
            raise ValueError(
                f"role {role!r} is sealed (manifest {short(self.sealed_digest(role))}): open it "
                "from its sealed store (--sealed-store DIR --campaign NAME)"
            )
        family = self.families.get(self.family_id, "")
        ids = list(pycvc.world_split_members(self.text, role, family=family))
        indices = [i for e in entries if isinstance(e, list) for i in range(e[0], e[1] + 1)]
        if len(ids) < len(indices):
            raise ValueError(f"role {role!r}: {len(ids)} ids for {len(indices)} members")
        worlds = [World(wid, self.family_id, i) for wid, i in zip(ids, indices, strict=False)]
        worlds += [self.listed(wid) for wid in ids[len(indices) :]]
        return RoleWorlds(self.id, self.family_id, role, worlds, source=self.path)

    def listed(self, wid: str, spec: str | None = None) -> World:
        """A world listed by its id: its spec (``spec``, else the registry's, else none) and its
        family, the one whose member at the spec's seed has this id."""
        spec = spec or self.registry.get(wid)
        family, index = "", None
        if spec is not None:
            seed = int(json.loads(spec).get("seed", -1))
            family = next((f for f in self.families if self._member(f, seed) == wid), "")
            index = seed if family else None
        return World(wid, family, index, spec)

    def _member(self, family: str, i: int) -> str:
        """The id of ``family``'s member ``i``, or "" outside its seeds."""
        lo, hi = self._seeds[family]
        if not lo <= i <= hi:
            return ""
        pycvc = pycvc_module()
        return pycvc.world_id(pycvc.world_family_member(self.families[family], i))

    def spec(self, w: World) -> str:
        """``w``'s spec text, checked against its id."""
        pycvc = pycvc_module()
        spec = w.spec
        if spec is None and w.family in self.families and w.index is not None:
            spec = pycvc.world_family_member(self.families[w.family], int(w.index))
        if spec is None:
            spec = self.registry.get(w.id)
        if spec is None:
            raise ValueError(f"world {w.short} is listed by id and no registry holds its spec: "
                             "pass --registry worlds.jsonl")  # fmt: skip
        got = pycvc.world_id(spec)
        if got != w.id:
            raise ValueError(f"world {w.short}: its spec's id is {short(got)}")
        return spec


class SplitSet:
    """Several splits read as one (``grl-snam train --worlds A.json --worlds B.json``, one split a
    family): a role is each split's role in turn (:meth:`role`), and a world's spec comes from
    the split of its family. ``id`` and ``family_id`` are lists, in the splits' order."""

    def __init__(self, splits):
        self.splits = list(splits)
        if not self.splits:
            raise ValueError("no split")
        self.id = [s.id for s in self.splits]
        self.family_id = [s.family_id for s in self.splits]
        if len(set(self.id)) != len(self.id):
            raise ValueError("a split is given twice")

    @property
    def roles(self) -> list[str]:
        return sorted(set.intersection(*(set(s.roles) for s in self.splits)))

    def sealed_digest(self, role: str) -> str:
        return next((d for d in (s.sealed_digest(role) for s in self.splits) if d), "")

    def role(self, role: str, first: int | None = None) -> RoleWorlds:
        """Each split's ``role`` in turn (its first ``first`` worlds, when given). Refuses a
        world in two splits' roles."""
        parts = [s.role(role) for s in self.splits]
        worlds, seen = [], set()
        for p in parts:
            for w in p.worlds if first is None else p.worlds[: int(first)]:
                if w.id in seen:
                    raise ValueError(f"world {w.short} is in role {role!r} of two splits")
                seen.add(w.id)
                worlds.append(w)
        return RoleWorlds(list(self.id), list(self.family_id), role, worlds,
                          source=",".join(p.source for p in parts))  # fmt: skip

    def listed(self, wid: str, spec: str | None = None) -> World:
        got = [s.listed(wid, spec) for s in self.splits]
        return next((w for w in got if w.family), got[0])

    def spec(self, w: World) -> str:
        for s in self.splits:
            if w.family and w.family == s.family_id:
                return s.spec(w)
        return self.splits[0].spec(w)


def read_splits(paths, *, families=(), registry=()):
    """A :class:`Split` for one path, a :class:`SplitSet` for several."""
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    splits = [Split(p, families=families, registry=registry) for p in paths]
    return splits[0] if len(splits) == 1 else SplitSet(splits)


def open_sealed(split: Split | None, digest: str, store, campaign: str, *, again=False,
                role="test") -> RoleWorlds:  # fmt: skip
    """A sealed set's worlds, opened from the sealed store ``store`` for ``campaign`` (libcvc
    logs the open, and refuses a campaign's second unless ``again``). Each manifest entry's spec,
    when it embeds one, makes the world; its ``payload`` (``{"pairs": [[sx, sy, gx, gy], ...]}``,
    metres) is kept by id."""
    pycvc = pycvc_module()
    text = pycvc.sealed_store_open(str(store), digest, campaign, again=again)
    ids = list(pycvc.world_manifest_ids(text))
    entries = {e["id"]: e for e in json.loads(text).get("worlds", [])}
    worlds, payloads = [], {}
    for wid in ids:
        e = entries.get(wid, {})
        spec = json.dumps(e["spec"], separators=(",", ":")) if e.get("spec") else None
        w = split.listed(wid, spec) if split is not None else World(wid, spec=spec)
        worlds.append(w)
        if e.get("payload") is not None:
            payloads[wid] = e["payload"]
    return RoleWorlds(split.id if split else "", split.family_id if split else "", role, worlds,
                      source=str(store), sealed=digest, payloads=payloads)  # fmt: skip


# --------------------------------------------------------------------------- data worlds


def bundle_hash(bundle_dir) -> str:
    """A city bundle's content hash, as libcvc's ``city_bundle_hash`` makes it: SHA-256 over every
    file but ``world.json`` and what is under ``export/``, in name order, each as its name, a NUL,
    its bytes' SHA-256 (hex) and a newline. A version-2 bundle's ``world.json`` records it."""
    root = Path(bundle_dir)
    lines = []
    for p in sorted(root.rglob("*"), key=lambda q: q.relative_to(root).as_posix().encode()):
        name = p.relative_to(root).as_posix()
        if not p.is_file() or name == "world.json" or name.startswith("export/"):
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        lines.append(name.encode() + b"\0" + h.hexdigest().encode() + b"\n")
    return hashlib.sha256(b"".join(lines)).hexdigest()


def data_world(bundle_dir) -> World:
    """A data world: the city bundle at ``bundle_dir`` (its ``nav_sdf.npz`` is what is scored),
    its id the bundle's content hash."""
    p = Path(bundle_dir)
    if not (p / "nav_sdf.npz").is_file():
        raise ValueError(f"{bundle_dir}: no nav_sdf.npz (grl-snam build-sdf {bundle_dir})")
    wj = p / "world.json"
    wid = ""
    if wj.is_file():
        wid = str(_read_json(wj).get("hash") or "")
    return World(wid or bundle_hash(p), kind="data", path=str(p.resolve()))


# --------------------------------------------------------------------------- scenes


@dataclass
class WorldScene:
    """One world as the trainer and the scorers use it: its SDF scene in the sim frame, the free
    start pool of its working region (sim units), and its record (id, digest, grid)."""

    world: World
    scene: object  # grl_snam.tools.sdf_eval.SdfScene
    pool: np.ndarray
    digest: str
    info: dict


def _sdf_scene(phi, nx, ny, bounds, center, scale, region, device):
    import grl_snam.sdf_nav as sdf_nav
    from grl_snam.tools import sdf_eval

    field = sdf_nav.SDFField(phi, nx, ny, bounds, center, scale, device=device)
    return sdf_eval.SdfScene(field, phi, list(bounds), list(center), scale, region)


def _pool(scene, rr: float) -> np.ndarray:
    from grl_snam.tools import sdf_eval

    return sdf_eval.free_pool(scene, rr)


class WorldScenes:
    """Each world's :class:`WorldScene`, built once and kept by its id (see the module
    docstring). ``split`` gives a family member's spec; ``inputs`` maps a spec's input name
    (``building_library``) to its file here; ``rr`` is the robot's radius in sim units (the
    start pool's clearance)."""

    def __init__(self, split: Split | None = None, *, cell_m: float = CELL_M, metres_per_unit:
                 float = 20.0, rr: float = 0.15, inputs=None, cache=None, keep: int = 32,
                 device="cpu", log=print):  # fmt: skip
        self.split = split
        self.cell_m = float(cell_m)
        self.scale = 1.0 / float(metres_per_unit)
        self.rr = float(rr)
        self.inputs = dict(inputs or {})
        self.cache = Path(cache) if cache else None
        self.keep = max(1, int(keep))
        self.device = device
        self.log = log
        self._kept: OrderedDict[str, WorldScene] = OrderedDict()
        self.made = 0

    def __call__(self, w: World) -> WorldScene:
        got = self._kept.get(w.id)
        if got is not None:
            self._kept.move_to_end(w.id)
            return got
        got = self._data(w) if w.kind == "data" else self._generated(w)
        self._kept[w.id] = got
        while len(self._kept) > self.keep:
            self._kept.popitem(last=False)
        return got

    def _file(self, w: World) -> Path | None:
        if self.cache is None:
            return None
        return self.cache / f"{w.id}.cell{self.cell_m:g}.sim{1.0 / self.scale:g}.npz"

    def _generated(self, w: World) -> WorldScene:
        import grl_snam.sdf_nav as sdf_nav

        path = self._file(w)
        if path is not None and path.is_file():
            d = np.load(path, allow_pickle=False)
            info = json.loads(str(d["info"]))
            if info.get("id") != w.id:
                raise ValueError(f"{path}: holds world {short(info.get('id', '?'))}")
            scene = _sdf_scene(d["phi"], d["normal_x"], d["normal_y"], info["bounds"],
                               info["center"], self.scale, info["region_m"], self.device)  # fmt: skip
            return WorldScene(w, scene, _pool(scene, self.rr), info["digest"], info)
        pycvc = pycvc_module()
        if self.split is None and w.spec is None:
            raise ValueError(f"world {w.short}: no spec")
        spec = self.split.spec(w) if self.split is not None else w.spec
        gw = pycvc.generate_world_from_spec(spec, self.inputs or None)
        if gw.world_id() != w.id:
            raise ValueError(f"world {w.short}: made {short(gw.world_id())}")
        dg = gw.digest()
        g = pycvc.nav_world_grid(gw.world(), self.cell_m)
        occ = np.asarray(g.occupancy()) != 0
        bounds = [float(b) for b in g.bounds()]
        center = [float(c) for c in g.center()]
        half = 0.5 * min(bounds[2] - bounds[0], bounds[3] - bounds[1])
        region = half - EDGE_M
        if region <= 0:
            raise ValueError(f"world {w.short}: {2 * half:g} m across leaves no working region")
        phi, nx, ny = sdf_nav.build_sdf(occ, bounds, self.scale)
        info = {"id": w.id, "digest": dg["digest"], "layers": dict(dg["layers"]),
                "family": w.family, "index": w.index, "cell_m": self.cell_m,
                "shape": [int(n) for n in occ.shape], "bounds": bounds, "center": center,
                "region_m": region, "blocked": round(float(occ.mean()), 5),
                "metres_per_unit": 1.0 / self.scale}  # fmt: skip
        self.made += 1
        self.log(f"world {w.short}: made, digest {dg['digest'][:12]}, {occ.shape[1]} x "
                 f"{occ.shape[0]} samples, {info['blocked']:.1%} blocked")  # fmt: skip
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, phi=phi, normal_x=nx, normal_y=ny, info=json.dumps(info))
            os.replace(tmp, path)
        scene = _sdf_scene(phi, nx, ny, bounds, center, self.scale, region, self.device)
        return WorldScene(w, scene, _pool(scene, self.rr), dg["digest"], info)

    def _data(self, w: World) -> WorldScene:
        from grl_snam.tools import sdf_eval

        npz = Path(w.path) / "nav_sdf.npz"
        scene = sdf_eval.load_scene(str(npz), device=self.device, scale=self.scale)
        sha = hashlib.sha256(npz.read_bytes()).hexdigest()
        info = {"id": w.id, "kind": "data", "path": w.path, "sdf_sha256": sha,
                "bounds": scene.bounds, "center": scene.center, "region_m": scene.region,
                "metres_per_unit": 1.0 / self.scale}  # fmt: skip
        # The pool in the sim frame (the npz's own frame is only how the file is written).
        return WorldScene(w, scene, _pool(scene, self.rr), "", info)


# --------------------------------------------------------------------------- pairs


def pair_seed(seed: int, world_id: str) -> np.random.SeedSequence:
    """The seed of a world's pairs: ``seed`` and the world's id, so a world's pairs do not
    depend on which split or run names it."""
    return np.random.SeedSequence([int(seed), int(world_id[:16], 16)])


def world_pairs(ws: WorldScene, n: int, seed: int, *, rr: float, pair_m=PAIR_M,
                margin: float = 0.02, tries: int = 200):  # fmt: skip
    """``n`` fixed ``(starts, goals)`` ``[n, 2]`` tensors on ``ws`` in the sim frame: a start from
    its free pool, a goal ``pair_m`` metres away at a uniform heading, free by ``rr + margin``
    and inside the working region (redrawn until it is; ``tries`` rounds, then an error)."""
    scene = ws.scene
    if not len(ws.pool):
        raise ValueError(f"world {ws.world.short}: no free start in its working region")
    rng = np.random.default_rng(pair_seed(seed, ws.world.id))
    d_lo, d_hi = (float(m) * scene.scale for m in pair_m)
    lim = scene.region_n
    starts: list = []
    goals: list = []
    for _ in range(tries):
        if len(starts) >= n:
            break
        m = 4 * (n - len(starts))
        s = ws.pool[rng.integers(0, len(ws.pool), m)]
        ang = rng.uniform(0.0, 2.0 * np.pi, m)
        dist = rng.uniform(d_lo, d_hi, m)
        g = (s + np.stack([np.cos(ang), np.sin(ang)], 1) * dist[:, None]).astype(np.float32)
        with torch.no_grad():
            phi, _ = scene.field.sample(torch.from_numpy(g).to(scene.field.dev))
        ok = (phi.cpu().numpy() > rr + margin) & (np.abs(g) < lim).all(1)
        starts += list(s[ok])
        goals += list(g[ok])
    if len(starts) < n:
        raise ValueError(f"world {ws.world.short}: {len(starts)} of {n} pairs {pair_m[0]:g}-"
                         f"{pair_m[1]:g} m apart fit in its working region")  # fmt: skip
    dev = scene.field.dev
    return (torch.from_numpy(np.stack(starts[:n])).to(dev),
            torch.from_numpy(np.stack(goals[:n])).to(dev))  # fmt: skip


def payload_pairs(ws: WorldScene, payload) -> tuple | None:
    """A sealed manifest's pairs for ``ws`` (``payload["pairs"]``, ``[sx, sy, gx, gy]`` in
    metres, world coordinates) as sim-frame ``(starts, goals)``, or None without them."""
    rows = (payload or {}).get("pairs")
    if not rows:
        return None
    a = np.asarray(rows, np.float64).reshape(-1, 4)
    cx, cy = ws.scene.center
    s = ((a[:, :2] - [cx, cy]) * ws.scene.scale).astype(np.float32)
    g = ((a[:, 2:] - [cx, cy]) * ws.scene.scale).astype(np.float32)
    dev = ws.scene.field.dev
    return torch.from_numpy(s).to(dev), torch.from_numpy(g).to(dev)


def split_pairs(total: int, count: int) -> list[int]:
    """``total`` pairs over ``count`` worlds, as evenly as can be (the first ones one more), at
    least one each."""
    count = max(1, int(count))
    base, extra = divmod(max(int(total), count), count)
    return [base + (1 if i < extra else 0) for i in range(count)]


def sample_worlds(worlds: list[World], n: int | None, seed: int) -> list[World]:
    """``n`` of ``worlds`` drawn without replacement with ``seed``, in the role's order (all of
    them when ``n`` is None or at least their number)."""
    if n is None or n <= 0 or n >= len(worlds):
        return list(worlds)
    pick = np.random.default_rng(seed).choice(len(worlds), size=n, replace=False)
    return [worlds[i] for i in sorted(int(i) for i in pick)]
