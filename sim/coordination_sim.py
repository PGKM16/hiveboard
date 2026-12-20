"""Agent-based simulation: how do equally skilled agents settle on ONE shared approach?

No LLMs: agent skill and judgement are parameters, so only the coordination rule varies.

World: `n_options` approaches with hidden quality q ~ U(q_low, q_high). An agent exploring
on its own finds approach j with probability proportional to exp(q_j / tau) (skill: better
approaches are found more often) and perceives quality with Gaussian noise `sigma`.
Sycophancy `s` pulls judgements toward what others favour: an inspector's perceived quality
becomes (1 - s) * own + s * 1.

A run succeeds if the whole group commits to one approach within `budget` agent turns
(one turn = one LLM call in a real system).

    python sim/coordination_sim.py              # comparison tables
    from coordination_sim import recommend      # best bee settings for measured sigma, s
"""

from __future__ import annotations

import math
import random
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiveboard import Config, NestSiteDecision  # noqa: E402


@dataclass(frozen=True)
class World:
    n_agents: int = 8
    n_options: int = 5
    budget: int = 40
    q_low: float = 0.2
    q_high: float = 1.0
    tau: float = 0.25


BASE = World()
CONTESTED = World(n_agents=8, n_options=12, budget=60, q_low=0.6, q_high=0.9)  # many similar options

BEES = dict(quorum=3, accept_quality=0.6, dance_max=1.0, attrition=0.25, follow_half=4.0)


def _qualities(w, rng):
    return [rng.uniform(w.q_low, w.q_high) for _ in range(w.n_options)]


def _discover(w, rng, q):
    return rng.choices(range(len(q)), [math.exp(x / w.tau) for x in q])[0]


def _perceive(rng, q, j, sigma):
    return min(1.0, max(0.0, q[j] + rng.gauss(0, sigma)))


# ---------------------------------------------------------------- mechanisms
# Each returns (unified, choice, calls, first_proposal).


def plurality_vote(w, rng, q, sigma, s):
    """Everyone proposes once, independently; the most common proposal wins."""
    props = [_discover(w, rng, q) for _ in range(w.n_agents)]
    counts = Counter(props)
    top = max(counts.values())
    return True, rng.choice(sorted(k for k, v in counts.items() if v == top)), w.n_agents, props[0]


def free_discussion(w, rng, q, sigma, s):
    """Round 0: everyone proposes independently. Then every round each agent reads all
    positions (one call each), judges proposals it has not judged yet, and takes the
    position with the best mix of own judgement and popularity. Stops at unanimity."""
    n = w.n_agents
    est = [dict() for _ in range(n)]
    pos = []
    for a in range(n):
        j = _discover(w, rng, q)
        est[a][j] = _perceive(rng, q, j, sigma)
        pos.append(j)
    first, calls = pos[0], n
    while len(set(pos)) > 1 and calls + n <= w.budget:
        share = Counter(pos)
        new = []
        for a in range(n):
            for j in share:
                if j not in est[a]:
                    est[a][j] = _perceive(rng, q, j, sigma)
            new.append(max(share, key=lambda j: (1 - s) * est[a][j] + s * share[j] / n))
        pos, calls = new, calls + n
    unified = len(set(pos)) == 1
    return unified, pos[0] if unified else None, calls, first


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def bees(w, rng, q, sigma, s, **override):
    """Honeybee nest-site selection, using hiveboard's NestSiteDecision unchanged."""
    clock = _Clock()
    nest = NestSiteDecision(Config(**{**BEES, **override}), clock, rng)
    calls, first = 0, None
    while calls < w.budget and nest.winner is None and clock.t < 500:
        for a in map(str, range(w.n_agents)):
            if calls >= w.budget or nest.winner is not None:
                break
            act = nest.next_action(a)
            if act is None:
                continue
            calls += 1
            if act["action"] == "explore":
                j = _discover(w, rng, q)
                first = j if first is None else first
                nest.report_explore(a, str(j), "", _perceive(rng, q, j, sigma))
            else:
                own = _perceive(rng, q, int(act["key"]), sigma)
                nest.report_inspect(a, act["key"], (1 - s) * own + s * 1.0)
        clock.t += 1
    unified = nest.winner is not None
    return unified, int(nest.winner) if unified else None, calls, first


MECHANISMS = {
    "free discussion": free_discussion,
    "plurality vote": plurality_vote,
    "bees": bees,
    "bees, no dance decay": lambda *a: bees(*a, attrition=0.0),
    "bees, no inspection": lambda *a: bees(*a, follow_half=float("inf")),
    "bees, consensus not quorum": None,  # filled per world (quorum = all agents)
}


# ---------------------------------------------------------------- evaluation


def evaluate(mech, sigma, s, world=BASE, trials=400):
    unified = best = lock = 0
    calls = regret = 0.0
    for t in range(trials):
        q = _qualities(world, random.Random(t))  # same worlds for every mechanism
        ok, choice, c, first = mech(world, random.Random(10_000 + t), q, sigma, s)
        calls += c
        if ok:
            unified += 1
            best += choice == max(range(len(q)), key=q.__getitem__)
            regret += max(q) - q[choice]
            lock += choice == first
    return {
        "unified": 100 * unified / trials,
        "best": 100 * best / trials,
        "regret": regret / unified if unified else float("nan"),
        "calls": calls / trials,
        "first": 100 * lock / unified if unified else float("nan"),
    }


def sigma_from_dprime(dprime, world=BASE):
    """Translate a measured separation d' (right vs wrong ratings) into the simulation's
    noise sigma, taking the typical quality gap between the best and second-best option
    of `world` as the difference the agents have to tell apart."""
    gap = (world.q_high - world.q_low) / (world.n_options + 1)
    return gap / max(dprime, 1e-6)


def recommend(sigma, s, world=BASE, trials=400, min_unified=99.0):
    """Sweep recruitment strength and quorum; return rows and the best setting:
    highest best-choice rate among settings that unify at least `min_unified` %, ties to fewer calls."""
    rows = []
    for fh in (1, 2, 4, 8, 16, float("inf")):
        for quorum in range(2, min(6, world.n_agents) + 1):
            r = evaluate(lambda *a: bees(*a, follow_half=fh, quorum=quorum), sigma, s, world, trials)
            rows.append({"follow_half": fh, "quorum": quorum, **r})
    ok = [r for r in rows if r["unified"] >= min_unified] or rows
    best = max(ok, key=lambda r: (round(r["best"]), -r["calls"]))
    return rows, best


def table(sigma_s_grid, world=BASE, trials=400):
    mechs = dict(MECHANISMS)
    mechs["bees, consensus not quorum"] = lambda *a: bees(*a, quorum=world.n_agents)
    res = {n: {c: evaluate(m, *c, world, trials) for c in sigma_s_grid} for n, m in mechs.items()}
    out = []
    for metric, label in [
        ("unified", "% runs that reach ONE shared approach within budget"),
        ("best", "% runs that unify on the BEST approach"),
        ("calls", "average agent turns (LLM calls) used"),
    ]:
        out.append(f"\n{label}")
        out.append(f"{'':28}" + "".join(f"  σ={sg:.2f}/s={s:.1f}" for sg, s in sigma_s_grid))
        for n in mechs:
            out.append(f"{n:28}" + "".join(f"{res[n][c][metric]:>15.1f}" for c in sigma_s_grid))
    return "\n".join(out)


if __name__ == "__main__":
    grid = [(sg, s) for sg in (0.05, 0.15, 0.3) for s in (0.0, 0.3, 0.6)]
    print("BASE world:", BASE, table(grid, BASE))
    print("\n\nCONTESTED world:", CONTESTED, table(grid, CONTESTED))
