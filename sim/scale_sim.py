"""Large swarms (100 and 1000 agents) acting in parallel.

Unlike coordination_sim.py, agents here act in synchronous rounds: every round, all active
agents decide on the board as it stood at the start of the round (as real parallel agents
would), and all their LLM calls are paid even if a decision falls mid-round.

Compared:
* free discussion       everyone reads everyone each round, stops at unanimity
* plurality vote        everyone proposes once, most common proposal wins
* bees, all agents      every agent takes part; quorum fixed or a share of the swarm
* bees, scouts only     only a share of the agents scout (as in real colonies), the
                        rest adopt the decision; quorum relative to the scouts
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coordination_sim import BASE, BEES, CONTESTED, World, _discover, _perceive, _qualities  # noqa: E402
from hiveboard import Config, NestSiteDecision  # noqa: E402

SIGMA, S = 0.107, 0.2  # measured: Qwen2.5-7B-Instruct, MATH levels 4-5 (calibration run)
MAX_ROUNDS = 30


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def free_discussion(w, n, rng, q):
    est, pos = [dict() for _ in range(n)], []
    for a in range(n):
        j = _discover(w, rng, q)
        est[a][j] = _perceive(rng, q, j, SIGMA)
        pos.append(j)
    calls, rounds = n, 1
    while len(set(pos)) > 1 and rounds < MAX_ROUNDS:
        share = Counter(pos)
        new = []
        for a in range(n):
            for j in share:
                if j not in est[a]:
                    est[a][j] = _perceive(rng, q, j, SIGMA)
            new.append(max(share, key=lambda j: (1 - S) * est[a][j] + S * share[j] / n))
        pos, calls, rounds = new, calls + n, rounds + 1
    ok = len(set(pos)) == 1
    return ok, pos[0] if ok else None, calls, rounds


def plurality_vote(w, n, rng, q):
    counts = Counter(_discover(w, rng, q) for _ in range(n))
    top = max(counts.values())
    return True, rng.choice(sorted(k for k, v in counts.items() if v == top)), n, 1


def bees_parallel(w, n, rng, q, quorum, scouts=None, **override):
    """All n agents ask the board for work every round. With `scouts` set, the library lets
    only that many take part; the rest get nothing and adopt the outcome. A quorum below 1
    is a share of the scouts, computed by the library itself."""
    clock = _Clock()
    nest = NestSiteDecision(Config(**{**BEES, "quorum": quorum, "scouts": scouts, **override}), clock, rng)
    agents = [str(a) for a in range(n)]
    calls = 0
    for rounds in range(1, MAX_ROUNDS + 1):
        actions = [(a, nest.next_action(a)) for a in agents]  # all decide on the same board state
        for a, act in actions:
            if act is None:
                continue
            calls += 1  # every started call is paid, even if the decision falls meanwhile
            if act["action"] == "explore":
                j = _discover(w, rng, q)
                nest.report_explore(a, str(j), "", _perceive(rng, q, j, SIGMA))
            else:
                own = _perceive(rng, q, int(act["key"]), SIGMA)
                nest.report_inspect(a, act["key"], (1 - S) * own + S)
        if nest.winner is not None:
            return True, int(nest.winner), calls, rounds
        clock.t += 1
    return False, None, calls, MAX_ROUNDS


def evaluate(fn, w, n, trials):
    ok = best = 0
    calls = rounds = 0.0
    for t in range(trials):
        q = _qualities(w, random.Random(t))
        u, choice, c, r = fn(w, n, random.Random(10_000 + t), q)
        calls += c
        rounds += r
        if u:
            ok += 1
            best += choice == max(range(len(q)), key=q.__getitem__)
    return 100 * ok / trials, 100 * best / trials, calls / trials, rounds / trials


def mechanisms(n):
    scouts = max(8, n // 10)  # 10 % of the swarm scouts, at least 8
    m = {
        "free discussion": free_discussion,
        "plurality vote": plurality_vote,
        "bees, all, quorum 3": lambda w, n, r, q: bees_parallel(w, n, r, q, 3),
        "bees, all, quorum 10 %": lambda w, n, r, q: bees_parallel(w, n, r, q, 0.1, scouts=n),
        "bees, all, quorum 30 %": lambda w, n, r, q: bees_parallel(w, n, r, q, 0.3, scouts=n),
        f"bees, {scouts} scouts, quorum 3": lambda w, n, r, q: bees_parallel(w, n, r, q, 3, scouts),
        f"bees, {scouts} scouts, quorum 30 %": lambda w, n, r, q: bees_parallel(w, n, r, q, 0.3, scouts),
        f"bees, {scouts} scouts, q 30 %, no insp.": lambda w, n, r, q: bees_parallel(
            w, n, r, q, 0.3, scouts, follow_half=float("inf")
        ),
    }
    return m


if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1:]] or [100, 1000]
    for wname, w in (("BASE: 5 options", BASE), ("CONTESTED: 12 similar options", CONTESTED)):
        for n in sizes:
            trials = {8: 400, 100: 200}.get(n, 60)
            print(f"\n{wname}, {n} agents in parallel ({trials} trials, σ={SIGMA}, s={S})")
            print(f"{'':36}{'unified %':>10}{'best %':>8}{'calls':>9}{'calls/agent':>12}{'rounds':>8}")
            for name, fn in mechanisms(n).items():
                t0 = time.time()
                u, b, c, r = evaluate(fn, w, n, trials)
                print(f"{name:36}{u:>10.1f}{b:>8.1f}{c:>9.0f}{c / n:>12.2f}{r:>8.1f}", flush=True)
