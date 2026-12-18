"""MAPPO on demo 2c, without communication or with a learned CommNet channel.

**MAPPO** (Yu et al., 2022): PPO with one actor shared by both robots (each told its role) and a
centralised critic. The actor reads only what a robot may know (:mod:`.env`: its local observation
and its own :class:`.env.Memory`); the critic reads the true global state (both robots, the
covered floor, the spills), and only in training, as MAPPO's critic does.

**CommNet** (Sukhbaatar et al., 2016), with ``--message N``: each decision, each robot's actor
turns its hidden state into a message of ``N`` floats and sends it; each acts on its own hidden
state and the message it receives in the same decision (CommNet's communication step; with two
robots the mean over the others is the other's message). Gradients flow through the messages in
training, so the robots learn what to say. A message costs ``4 N`` bytes (float32), counted per
robot per decision as CoPH's coverage messages and field packets are counted per robot. TarMAC's
targeted attention has nothing to choose between with one other robot, so CommNet stands for the
learned-communication family here.

**The learning curve** is over environment steps: decisions of 0.48 s (each four plant steps of
0.12 s), and episodes of at most 625 decisions. CoPH's step 2 measures its learning over
episodes, so the curve also counts the training episodes finished. Each iteration logs the
training episodes that ended (sampled actions, fresh seeds); every ``--eval-every`` iterations
the policy runs the ladder's ten seeds (81000-81009, never trained on), sampling with a fixed
seed, and those episodes are measured by ``coverage_demo.metrics``.

``python -m grl_snam.coph.baselines.mappo --out runs/mappo-open --floor open --iterations 250``
writes ``curve.jsonl`` (one line per iteration and per evaluation), ``checkpoint.pt`` (resumed
from if present) and, at the end, ``curve.json`` and the last evaluation's episodes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import coverage_demo as C
from .env import ACTIONS, GRID, MAP, OBS, STATE, TRAIN_SEEDS, Memory, VectorCoverage

FLOAT_BYTES = 4  # a message's floats are float32
DEFAULTS = dict(
    batch=32,  # episodes stepped together
    horizon=128,  # decisions per episode per iteration
    epochs=4,
    minibatches=4,
    lr=3e-4,
    gamma=0.99,  # per 0.48 s decision: a 48 s horizon
    lam=0.95,
    clip=0.2,
    entropy=0.01,
    value=0.5,
    grad=0.5,
)


def _conv(channels):
    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Flatten(),
    )


FLAT = 32 * ((GRID[0] + 1) // 2) * ((GRID[1] + 1) // 2)


class Actor(nn.Module):
    """Both robots' policy (shared weights): their local observations and memory maps in,
    action logits out; with ``message`` > 0, a CommNet channel of that many floats."""

    def __init__(self, message=0, hidden=256):
        super().__init__()
        self.message = int(message)
        self.maps = _conv(len(MAP))
        self.local = nn.Sequential(nn.Linear(OBS, 128), nn.ReLU())
        self.body = nn.Sequential(nn.Linear(FLAT + 128, hidden), nn.ReLU())
        heard = 0
        if self.message:
            self.say = nn.Linear(hidden, self.message)
            self.hear = nn.Sequential(nn.Linear(self.message, 64), nn.ReLU())
            heard = 64
        self.head = nn.Sequential(
            nn.Linear(hidden + heard, 128), nn.ReLU(), nn.Linear(128, len(ACTIONS))
        )

    def forward(self, obs, maps):
        """``obs`` (N, 2, OBS), ``maps`` (N, 2, len(MAP), *GRID): logits (N, 2, actions) and the
        messages sent (N, 2, message), or None."""
        n = obs.shape[0]
        h = self.body(
            torch.cat([self.maps(maps.flatten(0, 1)), self.local(obs.flatten(0, 1))], dim=-1)
        ).view(n, 2, -1)
        said = None
        if self.message:
            said = self.say(h)
            h = torch.cat([h, self.hear(said[:, [1, 0]])], dim=-1)
        return self.head(h), said


class Critic(nn.Module):
    """The centralised critic: the global state and a robot's role in, its value out."""

    def __init__(self, hidden=256):
        super().__init__()
        self.maps = _conv(len(STATE))
        self.body = nn.Sequential(nn.Linear(FLAT + 5 + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, maps, extra):
        z = torch.cat([self.maps(maps), extra], dim=-1)
        roles = torch.eye(2, dtype=z.dtype)
        both = torch.cat([z[:, None].expand(-1, 2, -1), roles.expand(z.shape[0], 2, 2)], dim=-1)
        return self.body(both).squeeze(-1)


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def evaluate(actor, name, seeds, arm, steps=C.STEPS, sample_seed=0, keep=False):
    """The policy on episodes ``seeds`` (sampling its actions with ``sample_seed``): each
    episode's metrics, and its records if ``keep``."""
    vec = VectorCoverage(name, steps=steps, seeds=list(seeds), auto_reset=False, record=True)
    mem = Memory(name, vec.batch)
    obs = vec.reset()
    mem.update(obs, vec.ep.time)
    gen = torch.Generator().manual_seed(int(sample_seed))
    while vec.ep.running.any():
        with torch.no_grad():
            logits, _ = actor(_t(obs), _t(mem.maps(obs)))
            probs = torch.softmax(logits, -1).reshape(-1, len(ACTIONS))
            act = torch.multinomial(probs, 1, generator=gen).view(-1, 2).numpy()
        obs, _, _ = vec.step(act)
        mem.update(obs, vec.ep.time)
    per = FLOAT_BYTES * actor.message
    records = [
        vec.record(
            e,
            arm,
            mem,
            bytes_sent=[dict(coverage=per * int(vec.decisions[e])) for _ in range(2)],
        )
        for e in range(vec.batch)
    ]
    out = [r["metrics"] for r in records]
    return (out, records) if keep else out


def _summary(metrics):
    """A batch of episodes' main numbers (means; done and covered as counts)."""

    def mean(key):
        v = [C.number(m[key]) for m in metrics]
        v = [x for x in v if math.isfinite(x)]
        return float(np.mean(v)) if v else None

    return dict(
        n=len(metrics),
        done=sum(m["outcome"] == "done" for m in metrics),
        covered=sum(m["time_to_cover"] is not None for m in metrics),
        time_to_cover=mean("time_to_cover"),
        cover_distance=mean("cover_distance"),
        covered_60=float(np.mean([m["coverage_at"]["60"] for m in metrics])),
        covered_120=float(np.mean([m["coverage_at"]["120"] for m in metrics])),
        covered_end=float(np.mean([m["covered"] for m in metrics])),
        task_time=mean("end") if any(m["outcome"] == "done" for m in metrics) else None,
        spills_cleaned=float(np.mean([m["spills_cleaned"] for m in metrics])),
        contacts=sum(m["outcome"] == "contact" for m in metrics),
        walls=sum(m["outcome"] == "wall" for m in metrics),
        bytes=float(np.mean([m["bytes_coverage"] + m["bytes_field"] for m in metrics])),
    )


def untrained(actor, name, seeds, arm, steps=C.STEPS):
    """The evaluation row for ``actor`` before any training (iteration 0)."""
    ev = evaluate(actor, name, seeds, arm, steps)
    return dict(kind="eval", iteration=0, decisions=0, episodes=0, **_summary(ev))


def _wait(pause):
    while pause and Path(pause).exists():
        time.sleep(30)


def train(
    out,
    name="open",
    message=0,
    iterations=250,
    seed=0,
    eval_every=10,
    eval_seeds=C.SEEDS,
    steps=C.STEPS,
    threads=4,
    pause=None,
    **hp,
):
    """Train MAPPO (``message`` 0) or CommNet (``message`` floats) on floor ``name``; write the
    curve and checkpoint under ``out``; return the curve's rows."""
    p = dict(DEFAULTS, **hp)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    arm = f"commnet{message}" if message else "mappo"
    actor, critic = Actor(message), Critic()
    params = list(actor.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=p["lr"], eps=1e-5)
    curve, start, counts = [], 0, dict(decisions=0, episodes=0, seconds=0.0)
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, weights_only=False)
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        opt.load_state_dict(saved["opt"])
        start, counts = saved["iteration"], saved["counts"]
        curve = [json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()]
    config = dict(
        floor=name, arm=arm, message=message, seed=seed, iterations=iterations, steps=steps, **p
    )
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    # Training seeds: TRAIN_SEEDS on, per run seed, never one twice (a resume starts past the
    # seeds already used: the batch's first ones and one per finished episode).
    first = TRAIN_SEEDS + seed * 100_000_000 + (counts["episodes"] + p["batch"] if start else 0)
    vec = VectorCoverage(name, batch=p["batch"], steps=steps, first_seed=first)
    mem = Memory(name, vec.batch)
    obs = vec.reset()
    mem.update(obs)
    b, T = vec.batch, p["horizon"]
    log = (out / "curve.jsonl").open("a", encoding="utf-8")
    if start == 0:
        # Where learning starts: the untrained policy, on the evaluation seeds. Evaluation samples
        # with its own generator, so this leaves training as it would be without it.
        row = untrained(actor, name, eval_seeds, arm, steps)
        log.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        curve.append(row)
    for it in range(start, iterations):
        _wait(pause)
        began = time.perf_counter()
        buf = {
            k: []
            for k in ("obs", "maps", "smaps", "extra", "act", "logp", "value", "reward", "ended")
        }
        for _ in range(T):
            maps = mem.maps(obs)
            smaps, extra = vec.state()
            with torch.no_grad():
                logits, _ = actor(_t(obs), _t(maps))
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                value = critic(_t(smaps), _t(extra))
            nxt, reward, ended = vec.step(act.numpy())
            for e in np.flatnonzero(ended):
                mem.reset(e)
            mem.update(nxt)
            for k, v in zip(
                buf,
                (obs, maps, smaps, extra, act.numpy(), dist.log_prob(act).numpy(), value.numpy()),
            ):
                buf[k].append(v)
            buf["reward"].append(reward)
            buf["ended"].append(ended)
            obs = nxt
        with torch.no_grad():
            smaps, extra = vec.state()
            last = critic(_t(smaps), _t(extra)).numpy()
        values = np.array(buf["value"])  # (T, B, 2)
        rewards = np.array(buf["reward"])[..., None].repeat(2, -1)
        ended = np.array(buf["ended"])[..., None].astype(float)
        adv = np.zeros_like(values)
        gae = np.zeros((b, 2))
        for t in reversed(range(T)):
            after = last if t == T - 1 else values[t + 1]
            delta = rewards[t] + p["gamma"] * after * (1 - ended[t]) - values[t]
            gae = delta + p["gamma"] * p["lam"] * (1 - ended[t]) * gae
            adv[t] = gae
        ret = adv + values
        flat = dict(
            obs=_t(np.array(buf["obs"])).flatten(0, 1),
            maps=_t(np.array(buf["maps"])).flatten(0, 1),
            smaps=_t(np.array(buf["smaps"])).flatten(0, 1),
            extra=_t(np.array(buf["extra"])).flatten(0, 1),
            act=torch.as_tensor(np.array(buf["act"])).flatten(0, 1),
            logp=_t(np.array(buf["logp"])).flatten(0, 1),
            adv=_t(adv).flatten(0, 1),
            ret=_t(ret).flatten(0, 1),
        )
        flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)
        n = flat["obs"].shape[0]
        size = max(1, n // p["minibatches"])
        stats = []
        for _ in range(p["epochs"]):
            order = torch.randperm(n)
            for k in range(0, n, size):
                idx = order[k : k + size]
                logits, _ = actor(flat["obs"][idx], flat["maps"][idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(flat["act"][idx])
                ratio = torch.exp(logp - flat["logp"][idx])
                a = flat["adv"][idx]
                policy = -torch.min(
                    ratio * a, torch.clamp(ratio, 1 - p["clip"], 1 + p["clip"]) * a
                ).mean()
                v = critic(flat["smaps"][idx], flat["extra"][idx])
                vloss = nn.functional.smooth_l1_loss(v, flat["ret"][idx])
                ent = dist.entropy().mean()
                loss = policy + p["value"] * vloss - p["entropy"] * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, p["grad"])
                opt.step()
                stats.append((policy.item(), vloss.item(), ent.item()))
        done_eps, vec.finished = vec.finished, []
        counts["decisions"] += b * T
        counts["episodes"] += len(done_eps)
        counts["seconds"] += time.perf_counter() - began
        row = dict(
            kind="train",
            iteration=it + 1,
            decisions=counts["decisions"],
            plant_steps=counts["decisions"] * 4,
            episodes=counts["episodes"],
            wall_seconds=round(counts["seconds"], 1),
            reward=float(np.array(buf["reward"]).sum() / b),
            policy_loss=float(np.mean([s[0] for s in stats])),
            value_loss=float(np.mean([s[1] for s in stats])),
            entropy=float(np.mean([s[2] for s in stats])),
            finished=len(done_eps),
            done=sum(d["outcome"] == "done" for d in done_eps),
            covered_end=_mean([d["covered"] for d in done_eps]),
            covered_60=_mean([d["covered_60"] for d in done_eps]),
            covered_120=_mean([d["covered_120"] for d in done_eps]),
            time_to_cover=_mean([d["time_to_cover"] for d in done_eps]),
        )
        rows = [row]
        if (it + 1) % eval_every == 0 or it + 1 == iterations:
            ev = evaluate(actor, name, eval_seeds, arm, steps)
            final = dict(config=config, iteration=it + 1, decisions=counts["decisions"], metrics=ev)
            (out / "final.json").write_text(json.dumps(C._finite(final)), encoding="utf-8")
            rows.append(
                dict(
                    kind="eval",
                    iteration=it + 1,
                    decisions=counts["decisions"],
                    episodes=counts["episodes"],
                    **_summary(ev),
                )
            )
            torch.save(
                dict(
                    actor=actor.state_dict(),
                    critic=critic.state_dict(),
                    opt=opt.state_dict(),
                    iteration=it + 1,
                    counts=counts,
                    config=config,
                ),
                ckpt,
            )
        for r in rows:
            log.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
        log.flush()
        curve += rows
    log.close()
    (out / "curve.json").write_text(json.dumps(dict(config=config, curve=curve), indent=1))
    return curve


def _mean(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floor", default="open")
    ap.add_argument("--message", type=int, default=0, help="CommNet floats per message (0: none)")
    ap.add_argument("--iterations", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pause-while", default=None)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    args = vars(ap.parse_args(argv))
    out = args.pop("out")
    return train(
        out,
        name=args.pop("floor"),
        message=args.pop("message"),
        iterations=args.pop("iterations"),
        seed=args.pop("seed"),
        eval_every=args.pop("eval_every"),
        steps=args.pop("steps"),
        threads=args.pop("threads"),
        pause=args.pop("pause_while"),
        **args,
    )


if __name__ == "__main__":
    main()
