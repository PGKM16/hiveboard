"""Collective decisions modelled on honeybee nest-site selection.

Biology (Seeley & Buhrman 1999; Seeley & Visscher 2004; Passino & Seeley 2006;
Seeley et al. 2012) mapped to agents:

* Site      = one option, identified by a key (e.g. the final answer). Two scouts who
              find the same answer have found the same site.
* Explore   = an uncommitted agent works out a solution on its own and rates it.
* Dance     = a committed agent advertises its site. Strength is proportional to the
              quality it perceived and declines linearly over time (dance attrition),
              so every advocate eventually falls silent unless the site wins first.
* Follow    = an uncommitted agent picks a dance to follow with probability rising with
              total dance activity, choosing a site in proportion to its dance strength.
* Inspect   = the follower assesses the site itself and dances only if it finds the
              quality acceptable. A poor rating means "no dance", not a veto.
* Quorum    = the decision is made once enough agents are committed to one site at the
              same time, without waiting for consensus. Like a bee sensing how crowded a
              site is, only the board counts; agents never see how close a site is to it.
* Scouts    = in a real swarm only a few hundred of the thousands of bees scout. The rest
              wait in the cluster, learn nothing about the options, and follow once the
              swarm lifts off. With `scouts` set, only that many agents take part; every
              other agent gets no work on the decision and no view of it, only its result.
              The quorum can then be a share of the scouts (e.g. 0.3), which is what lets
              large swarms turn their size into better decisions (sim/scale_sim.py).

Only Explore and Inspect need an LLM call; dancing and following are free.

Real swarms also use stop signals (cross-inhibition). They are deliberately left out:
in simulation they added nothing that dance decay does not already provide, while
decay itself is essential: without it a swarm with many similar options stalls, every
agent committed to a different site and none at quorum (sim/coordination_sim.py).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Site:
    key: str
    contents: list[tuple[str, str]] = field(default_factory=list)  # (discoverer, content)
    discoverers: set[str] = field(default_factory=set)
    commits: int = 0  # how often any agent committed to it
    assessments: list[tuple[str, float, str]] = field(default_factory=list)  # (agent, quality, explore|inspect)


class NestSiteDecision:
    """Agent-paced nest-site selection.

    `config` needs: quorum, accept_quality, dance_max, attrition, follow_half, scouts.
    quorum >= 1 is a number of agents; 0 < quorum < 1 is a share of `scouts`.
    """

    def __init__(self, config, clock: Callable[[], float], rng: random.Random):
        self.config = config
        self._clock = clock
        self._rng = rng
        self.sites: dict[str, Site] = {}
        self._commitments: dict[str, tuple[str, float, float]] = {}  # agent -> (key, start strength, since)
        self._scouts: set[str] = set()  # agents that have taken part
        self.winner: Optional[str] = None
        self.quorum = self._quorum_size(config)

    @staticmethod
    def _quorum_size(c) -> int:
        q, scouts = c.quorum, getattr(c, "scouts", None)
        if scouts is not None and scouts < 1:
            raise ValueError("scouts must be at least 1")
        if getattr(c, "max_trips", None) is not None and c.max_trips < 1:
            raise ValueError("max_trips must be at least 1")
        if q >= 1:
            return int(q)
        if q <= 0:
            raise ValueError("quorum must be positive")
        if scouts is None:
            raise ValueError("a quorum given as a share (0 < quorum < 1) needs `scouts` to be set")
        return max(1, math.ceil(q * scouts))

    # ------------------------------------------------------------------ state

    def strength(self, agent: str) -> float:
        entry = self._commitments.get(agent)
        if entry is None:
            return 0.0
        _, start, since = entry
        return max(0.0, start - self.config.attrition * (self._clock() - since))

    def site_of(self, agent: str) -> Optional[str]:
        return self._commitments[agent][0] if self.strength(agent) > 0 else None

    def advocates(self, key: str) -> list[str]:
        return [a for a, (k, _, _) in self._commitments.items() if k == key and self.strength(a) > 0]

    def dance(self, key: str) -> float:
        return sum(self.strength(a) for a in self.advocates(key))

    # ------------------------------------------------------------------ agent moves

    def is_scout(self, agent: str) -> bool:
        """True if the agent may take part: it already has, or scout places are left."""
        limit = getattr(self.config, "scouts", None)
        return agent in self._scouts or limit is None or len(self._scouts) < limit

    def next_action(self, agent: str) -> Optional[dict]:
        """What an agent should do now: explore, inspect a danced site, or nothing.

        Returns None once decided, while the agent is still dancing for a site, and for
        agents that are not scouts (all scout places taken by others).
        """
        if self.winner is not None or self.site_of(agent) is not None or not self.is_scout(agent):
            return None
        self._scouts.add(agent)
        dances = {k: self.dance(k) for k in self.sites}
        total = sum(dances.values())
        if total > 0 and self._rng.random() < total / (total + self.config.follow_half):
            pick, acc = self._rng.random() * total, 0.0
            for key, d in dances.items():
                acc += d
                if d > 0 and pick < acc:
                    break
            _, content = self._rng.choice(self.sites[key].contents)
            return {"action": "inspect", "key": key, "content": content}
        return {"action": "explore"}

    def report_explore(self, agent: str, key: Optional[str], content: str, quality: float) -> None:
        """Result of exploring. key=None means the agent found nothing usable."""
        if self.winner is not None or key is None:
            return
        key = str(key)
        site = self.sites.setdefault(key, Site(key))
        site.contents.append((agent, content))
        site.discoverers.add(agent)
        site.assessments.append((agent, quality, "explore"))
        self._commit(agent, key, quality)

    def report_inspect(self, agent: str, key: str, quality: float) -> None:
        if self.winner is not None:
            return
        site = self.sites[str(key)]
        site.assessments.append((agent, quality, "inspect"))
        self._commit(agent, site.key, quality)

    # ------------------------------------------------------------------ internals

    def _commit(self, agent: str, key: str, quality: float) -> None:
        c = self.config
        quality = min(1.0, max(0.0, float(quality)))
        if quality < c.accept_quality:
            return  # not good enough to dance for
        self._commitments[agent] = (key, c.dance_max * quality, self._clock())
        self.sites[key].commits += 1
        if len(self.advocates(key)) >= self.quorum:
            self.winner = key

    def state(self) -> dict:
        """Everything needed to restore this decision later (JSON-serialisable)."""
        return {
            "sites": [
                {
                    "key": s.key,
                    "contents": [list(c) for c in s.contents],
                    "discoverers": sorted(s.discoverers),
                    "commits": s.commits,
                    "assessments": [list(a) for a in s.assessments],
                }
                for s in self.sites.values()
            ],
            "commitments": {a: list(c) for a, c in self._commitments.items()},
            "scouts": sorted(self._scouts),
            "winner": self.winner,
        }

    def restore(self, state: dict) -> None:
        self.sites = {
            s["key"]: Site(
                s["key"],
                [tuple(c) for c in s["contents"]],
                set(s["discoverers"]),
                s["commits"],
                [tuple(a) for a in s["assessments"]],
            )
            for s in state["sites"]
        }
        self._commitments = {a: tuple(c) for a, c in state["commitments"].items()}
        self._scouts = set(state["scouts"])
        self.winner = state["winner"]

    def summary(self) -> list[dict]:
        out = []
        for s in self.sites.values():
            qs = [q for _, q, _ in s.assessments]
            out.append(
                {
                    "key": s.key,
                    "discovered_by": len(s.discoverers),
                    "advocates": len(self.advocates(s.key)),
                    "commits": s.commits,
                    "mean_quality": round(sum(qs) / len(qs), 3) if qs else None,
                }
            )
        return out
