"""Shared task board for LLM agent swarms.

Agents never message each other; they only read and write the board. Every change is
also appended to a history (Board.history) for humans and reviewing agents; worker agents
never see it, because knowing what others proposed and rated would bias their judgement. Two mechanisms from eusocial
insects run on the board:

* Division of labour by response thresholds (Bonabeau et al. 1996; Theraulaz et al.
  1998). Every open task has a stimulus that grows while it waits and with the number
  of tasks blocked on it. An agent meeting a task engages with probability
  s^n / (s^n + theta^n). Doing a task type lowers the agent's threshold for it (more so
  on success, cf. Ravary et al. 2007); thresholds for types it is not doing slowly rise
  (forgetting). Specialists emerge without anyone assigning roles.

* Collective decisions by honeybee nest-site selection (see nest.py). A decision task is
  solved by agents exploring options, dancing for good ones (with decaying strength),
  inspecting danced options, and committing at a quorum.

A board lives in memory. Board.open(path) keeps it in a SQLite file instead, so it survives
restarts (see store.py). With Config.claim_timeout set, work held by an agent that stopped
answering goes back on the board.
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Iterable, Optional

from .nest import NestSiteDecision


@dataclass
class Config:
    # division of labour
    growth_rate: float = 0.05  # stimulus added per time unit a task waits
    dependent_weight: float = 0.5  # stimulus added per open task blocked on this one
    default_threshold: float = 1.0
    steepness: float = 2.0  # n in s^n / (s^n + theta^n)
    learn_rate: float = 0.15  # threshold drop on success (rise on failure)
    forget_rate: float = 0.02  # threshold rise for the agent's other task types
    min_threshold: float = 0.1
    max_threshold: float = 5.0
    # nest-site decisions
    quorum: float = 3  # agents committed to one site at the same time; 0 < quorum < 1 = share of scouts
    scouts: Optional[int] = None  # agents that may take part in a decision; None = all
    max_trips: Optional[int] = None  # explorations, inspections and rejected proposals per decision; None = no limit
    accept_quality: float = 0.5  # minimum perceived quality (0..1) to dance
    dance_max: float = 1.0  # dance strength for a perfect site
    attrition: float = 0.01  # dance strength lost per time unit
    follow_half: float = 8.0  # total dance strength at which following is a coin flip (calibrated: 8 best)
    # crashed agents
    claim_timeout: Optional[float] = None  # time after which a claimed task or decision action goes back; None = never


REPORT_WITH = {"work": "complete_task", "explore": "submit_candidate", "inspect": "assess_candidate"}  # by kind of task


@dataclass
class Task:
    id: str
    type: str
    description: str
    priority: float
    depends_on: list[str]
    opened_at: float
    status: str = "open"  # open | claimed | done | undecided (a decision that used up max_trips)
    claimed_by: Optional[str] = None
    result: Optional[str] = None
    nest: Optional[NestSiteDecision] = None  # set on decision tasks
    pending: dict[str, dict] = field(default_factory=dict)  # decision tasks: agent -> handed-out action
    claimed_at: Optional[float] = None
    expired_by: Optional[str] = None  # work tasks: agent whose claim timed out; may still finish it
    expired: dict[str, dict] = field(default_factory=dict)  # decision tasks: timed-out actions, still accepted
    trips: int = 0  # decision tasks: explorations, inspections and rejected proposals so far

    @property
    def decision(self) -> bool:
        return self.nest is not None


class BoardError(Exception):
    """Raised when an agent makes an invalid move (wrong task, not claimed, ...)."""


class Rejected(Exception):
    """Raise this in an option_key to turn a proposal down; the agent reads the message, keeps its
    task and can improve. Say what is wrong with the proposal, never what others proposed."""


class Board:
    def __init__(
        self,
        config: Optional[Config] = None,
        clock: Callable[[], float] = time.monotonic,
        rng: Optional[random.Random] = None,
        store=None,
        option_key: Optional[Callable[[dict], Optional[str]]] = None,
    ):
        """option_key decides which proposals are the same option. It gets a proposal as a dict
        (task_id, type, description, content, key as the agent wrote it, and known: the keys of
        the options so far) and returns the key to file it under: one of `known` if it is the
        same option, a new one otherwise. If the proposal is unusable, it raises Rejected with the
        reason, or returns None; the agent keeps its task and can submit again. Without it, the
        agents' own keys are compared as they are. It is code, so a board file does not keep it:
        pass it again to Board.open. It may be called more than once for a proposal."""
        self.config = config or Config()
        self._clock = clock
        self._rng = rng or random.Random()
        self._lock = threading.RLock()
        self._tasks: dict[str, Task] = {}
        self._thresholds: dict[str, dict[str, float]] = {}
        self._next_id = 1
        self._history: list[dict] = []
        self._store = store
        self._option_key = option_key
        self._moved: set[str] = set()  # agents whose thresholds changed since the last save

    @classmethod
    def open(
        cls,
        path: str,
        config: Optional[Config] = None,
        rng: Optional[random.Random] = None,
        option_key: Optional[Callable[[dict], Optional[str]]] = None,
    ) -> "Board":
        """A board kept in the SQLite file at `path`: loaded if the file exists, created otherwise.

        `config` replaces the saved default settings (decisions already posted keep theirs);
        without it the saved settings are used. The board's clock resumes where it stopped,
        so time while no process had the board open does not count (dances do not fade).
        """
        from .store import SQLiteStore

        store = SQLiteStore(os.fspath(path))
        saved = store.load()
        if saved is None:
            board = cls(config, rng=rng, store=store, option_key=option_key)
        else:
            start, offset = time.monotonic(), saved["now"]
            board = cls(
                config or Config(**saved["config"]),
                clock=lambda: offset + (time.monotonic() - start),
                rng=rng,
                store=store,
                option_key=option_key,
            )
            board._restore(saved)
        store.save_config(board.config)
        return board

    def close(self) -> None:
        """Release the board file (nothing to do for a board in memory)."""
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None

    # ------------------------------------------------------------------ posting

    def post_task(
        self,
        type: str,
        description: str,
        priority: float = 1.0,
        depends_on: Iterable[str] = (),
        decision: bool = False,
        agent_id: Optional[str] = None,
        quorum: Optional[float] = None,
        scouts: Optional[int] = None,
        max_trips: Optional[int] = None,
    ) -> str:
        """Add a task. With decision=True it is solved by nest-site selection.

        quorum, scouts and max_trips override the board's Config for this decision only, e.g.
        scouts=100, quorum=0.3 for a large swarm: 100 agents take part, the rest wait for
        the result, and an option wins once 30 of the scouts back it at the same time.
        """
        with self._lock:
            deps = list(depends_on)
            missing = [d for d in deps if d not in self._tasks]
            if missing:
                raise BoardError(f"unknown dependencies: {missing}")
            settings = {"quorum": quorum, "scouts": scouts, "max_trips": max_trips}
            overrides = {k: v for k, v in settings.items() if v is not None}
            if overrides and not decision:
                raise BoardError("quorum, scouts and max_trips only apply to decision tasks")
            try:
                nest = (
                    NestSiteDecision(replace(self.config, **overrides), self._clock, self._rng) if decision else None
                )
            except ValueError as e:
                raise BoardError(str(e)) from None
            tid = f"t{self._next_id}"
            self._next_id += 1
            self._tasks[tid] = Task(tid, type, description, float(priority), deps, self._clock(), nest=nest)
            self._record(agent_id, "posted", tid, type=type, decision=decision, description=description[:200])
            return tid

    # ------------------------------------------------------------------ division of labour

    def response_probability(self, stimulus: float, threshold: float) -> float:
        if stimulus <= 0:
            return 0.0
        n = self.config.steepness
        return stimulus**n / (stimulus**n + threshold**n)

    def claim_next(self, agent_id: str, types: Optional[Iterable[str]] = None) -> Optional[dict]:
        """Let the agent meet open tasks, most urgent first; it engages with the first
        one its response function accepts. Returns None if it engages with none."""
        allowed = set(types) if types is not None else None
        with self._lock:
            now = self._clock()
            self._expire(now)
            options = [
                (self._stimulus(t, now), t)
                for t in self._tasks.values()
                if (allowed is None or t.type in allowed) and self._claimable(t, agent_id)
            ]
            options.sort(key=lambda x: -x[0])
            for s, task in options:
                if self._rng.random() >= self.response_probability(s, self.threshold(agent_id, task.type)):
                    continue
                if task.decision:
                    action = task.nest.next_action(agent_id)
                    if action is None:
                        continue
                    task.trips += 1
                    task.pending[agent_id] = {**action, "at": now}
                    task.expired.pop(agent_id, None)
                    self._record(agent_id, action["action"] + "s", task.id, **({"key": action["key"]} if "key" in action else {}))
                    return self._decision_view(task, action)
                task.status, task.claimed_by, task.claimed_at, task.expired_by = "claimed", agent_id, now, None
                self._record(agent_id, "claimed", task.id)
                return self._view(task)
            return None

    def has_task(self, agent_id: str) -> bool:
        """True while the agent holds a task it has not reported on. For the code that runs an
        agent: stop calling its model once this is False. A decision reached meanwhile frees
        everyone still working on it."""
        with self._lock:
            self._expire(self._clock())
            return any(
                t.claimed_by == agent_id if t.status == "claimed" else t.status == "open" and agent_id in t.pending
                for t in self._tasks.values()
            )

    def complete_task(self, agent_id: str, task_id: str, success: bool, result: str = "") -> dict:
        """Finish a work task. Failure reopens it; both outcomes update thresholds."""
        with self._lock:
            task = self._claimed(task_id, agent_id)
            self._learn(agent_id, task.type, success)
            if success:
                task.status, task.result = "done", result
            else:
                task.status, task.claimed_by, task.claimed_at = "open", None, None
            self._record(agent_id, "completed" if success else "failed", task.id)
            return {"task_id": task.id, "status": task.status}

    def release_task(self, agent_id: str, task_id: str) -> dict:
        """Give a claimed task (or a handed-out decision action) back, without learning."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None and task.decision and (
                task.pending.pop(agent_id, None) or task.expired.pop(agent_id, None)
            ) is not None:
                self._record(agent_id, "released", task.id)
                self._stop_if_spent(task)
                return {"task_id": task.id, "status": task.status}
            task = self._claimed(task_id, agent_id)
            task.status, task.claimed_by, task.claimed_at = "open", None, None
            self._record(agent_id, "released", task.id)
            return {"task_id": task.id, "status": task.status}

    # ------------------------------------------------------------------ nest-site decisions

    def submit_candidate(
        self, agent_id: str, task_id: str, content: str, key: Optional[str], quality: float
    ) -> dict:
        """Report what an exploring agent found.

        key identifies the option, e.g. the final answer in canonical form, so that the
        same answer found by different agents counts as the same site. key=None means
        nothing usable was found. quality (0..1) is the agent's own assessment.
        The board's option_key, if set, has the last word on the key. If it turns the proposal
        down, the answer has the reason under "rejected" and the agent keeps its task.
        """
        filed, known, reason = key, None, None
        while True:
            with self._lock:
                task, action = self._decision_action(task_id, agent_id, "explore", take=False)
                if action is not None and reason is not None:
                    return self._reject(task, action, agent_id, reason)
                current = list(task.nest.sites)
                if action is None or self._option_key is None or key is None or known == current:
                    if action is not None:
                        self._decision_action(task_id, agent_id, "explore")
                        task.nest.report_explore(agent_id, filed, content, quality)
                        self._record(agent_id, "proposed", task.id, key=filed, quality=round(float(quality), 3))
                    # the agent sees its own key: another spelling would tell it that others found this option
                    return {**self._after_nest(task, agent_id), "committed_to": str(key) if task.nest.site_of(agent_id) else None}
                known = current
                proposal = {"task_id": task.id, "type": task.type, "description": task.description,
                            "content": content, "key": str(key), "known": list(known)}
            try:
                filed = self._option_key(proposal)  # outside the lock: it may run tests, and other agents go on meanwhile
                if filed is None:
                    reason = "it is not a usable solution to this task"
                else:
                    filed = str(filed)
            except Rejected as e:
                reason = str(e) or "it is not a usable solution to this task"

    def assess_candidate(self, agent_id: str, task_id: str, quality: float) -> dict:
        """Report an inspecting agent's own quality rating (0..1) of the site it was sent to."""
        with self._lock:
            task, action = self._decision_action(task_id, agent_id, "inspect")
            if action is not None:
                task.nest.report_inspect(agent_id, action["key"], quality)
                self._record(agent_id, "assessed", task.id, key=action["key"], quality=round(float(quality), 3))
            return self._after_nest(task, agent_id)

    def get_decision(self, task_id: str) -> dict:
        with self._lock:
            task = self._tasks[task_id]
            if not task.decision:
                raise BoardError(f"{task_id} is not a decision task")
            return {
                "task_id": task.id,
                "status": task.status,
                "winner": task.nest.winner,
                "result": task.result,
                "sites": task.nest.summary(),
            }

    # ------------------------------------------------------------------ history

    def history(self, since: int = 0, task_id: Optional[str] = None, limit: int = 100) -> list[dict]:
        """Board events with seq > since, oldest first, optionally for one task.

        Each event: seq, time, agent, action, task_id and a few short details. Content such
        as full solutions stays on the tasks; the history only says who did what, when.
        """
        with self._lock:
            events = [e for e in self._history if e["seq"] > since and (task_id is None or e["task_id"] == task_id)]
            return [dict(e) for e in events[:limit]]

    # ------------------------------------------------------------------ inspection

    def threshold(self, agent_id: str, task_type: str) -> float:
        with self._lock:
            return self._thresholds.get(agent_id, {}).get(task_type, self.config.default_threshold)

    def thresholds(self, agent_id: str) -> dict[str, float]:
        with self._lock:
            return dict(self._thresholds.get(agent_id, {}))

    def stimulus(self, task_id: str) -> float:
        with self._lock:
            return self._stimulus(self._tasks[task_id], self._clock())

    def task(self, task_id: str) -> dict:
        with self._lock:
            t = self._tasks[task_id]
            return {"task_id": t.id, "type": t.type, "status": t.status, "result": t.result, "claimed_by": t.claimed_by}

    def snapshot(self) -> list[dict]:
        with self._lock:
            now = self._clock()
            return [
                {
                    "task_id": t.id,
                    "type": t.type,
                    "status": t.status,
                    "claimed_by": t.claimed_by,
                    "stimulus": round(self._stimulus(t, now), 3),
                }
                for t in self._tasks.values()
            ]

    # ------------------------------------------------------------------ internals

    def _record(self, agent_id: Optional[str], action: str, task_id: str, **details) -> None:
        """Append to the history. Every change to the board ends here, so this also saves it."""
        now = self._clock()
        event = {"seq": len(self._history) + 1, "time": now, "agent": agent_id, "action": action, "task_id": task_id, **details}
        self._history.append(event)
        if self._store is not None:
            moved = {a: self._thresholds[a] for a in self._moved}
            self._store.save(now, self._next_id, self._task_state(self._tasks[task_id]), moved, event)
        self._moved.clear()

    def _expire(self, now: float) -> None:
        """Hand back claims and decision actions held longer than claim_timeout."""
        limit = self.config.claim_timeout
        if limit is None:
            return
        for task in self._tasks.values():
            if task.status == "claimed" and now - task.claimed_at > limit:
                agent = task.claimed_by
                task.status, task.claimed_by, task.claimed_at, task.expired_by = "open", None, None, agent
                self._record(None, "expired", task.id, held_by=agent)
            for agent, action in list(task.pending.items()):
                if now - action["at"] > limit:
                    task.expired[agent] = task.pending.pop(agent)
                    self._record(None, "expired", task.id, held_by=agent)
                    self._stop_if_spent(task)

    def _stop_if_spent(self, task: Task) -> None:
        """End a decision that has used up its trips, once nobody is still working on it."""
        limit = task.nest.config.max_trips
        if task.status == "open" and limit is not None and task.trips >= limit and not task.pending:
            task.status = "undecided"
            task.expired.clear()
            self._record(None, "stopped", task.id, trips=task.trips)

    def _reject(self, task: Task, action: dict, agent_id: str, reason: str) -> dict:
        """Turn a proposal down. The agent keeps its task and can submit again while trips are left."""
        task.trips += 1
        task.expired.pop(agent_id, None)
        limit = task.nest.config.max_trips
        again = limit is None or task.trips < limit
        if again:
            task.pending[agent_id] = {**action, "at": self._clock()}
        else:
            task.pending.pop(agent_id, None)
        self._record(agent_id, "rejected", task.id, reason=reason[:200])
        self._stop_if_spent(task)
        answer = {"task_id": task.id, "status": task.status, "rejected": reason}
        if again:
            answer["next"] = "You still have this task. Fix the problem and call submit_candidate again, or with key null to give up."
        return answer

    def _learn(self, agent_id: str, task_type: str, success: bool) -> None:
        c = self.config
        own = self._thresholds.setdefault(agent_id, {})
        for other in own:
            if other != task_type:
                own[other] = min(c.max_threshold, own[other] + c.forget_rate)
        theta = self.threshold(agent_id, task_type) + (-c.learn_rate if success else c.learn_rate)
        own[task_type] = min(c.max_threshold, max(c.min_threshold, theta))
        self._moved.add(agent_id)

    def _stimulus(self, task: Task, now: float) -> float:
        c = self.config
        s = task.priority + c.growth_rate * max(0.0, now - task.opened_at)
        return s + c.dependent_weight * sum(
            1 for t in self._tasks.values() if task.id in t.depends_on and t.status != "done"
        )

    def _claimable(self, task: Task, agent_id: str) -> bool:
        if task.status != "open":
            return False
        if any(self._tasks[d].status != "done" for d in task.depends_on):
            return False
        if task.decision:  # non-scouts do not even see the decision task
            limit = task.nest.config.max_trips
            if limit is not None and task.trips >= limit:
                return False
            return agent_id not in task.pending and task.nest.site_of(agent_id) is None and task.nest.is_scout(agent_id)
        return True

    def _claimed(self, task_id: str, agent_id: str) -> Task:
        task = self._tasks.get(task_id)
        if task is None:
            raise BoardError(f"unknown task {task_id}")
        if task.decision:
            action = task.pending.get(agent_id) or task.expired.get(agent_id)
            if action is None:
                raise BoardError(f"you hold no task on {task_id}; call claim_next")
            raise BoardError(f"{task_id} is an {action['action']!r} task, not 'work': report with {REPORT_WITH[action['action']]}")
        if task.status == "open" and task.expired_by == agent_id:
            task.status, task.claimed_by, task.expired_by = "claimed", agent_id, None  # late, but nobody took it over
        if task.status != "claimed" or task.claimed_by != agent_id:
            raise BoardError(f"{task_id} is not claimed by {agent_id}")
        return task

    def _decision_action(self, task_id: str, agent_id: str, kind: str, take: bool = True) -> tuple[Task, Optional[dict]]:
        """The decision task an agent reports on and the action it was given, None if the swarm has
        decided meanwhile. Raises if it was not asked to do this. `take` ends the action."""
        task = self._tasks.get(task_id)
        if task is None:
            raise BoardError(f"unknown task {task_id}")
        if not task.decision:
            raise BoardError(f"{task_id} is a 'work' task: report with complete_task")
        if task.status != "open":
            task.pending.pop(agent_id, None)
            return task, None  # decided meanwhile: the report is simply not needed any more
        held = task.pending if agent_id in task.pending else task.expired  # late reports still count
        action = held.get(agent_id)
        if action is None:
            raise BoardError(f"you were not asked to {kind} on {task_id}; call claim_next")
        if action["action"] != kind:
            raise BoardError(f"you were asked to {action['action']} on {task_id}: report with {REPORT_WITH[action['action']]}")
        if take:
            del held[agent_id]
        return task, action

    def _after_nest(self, task: Task, agent_id: str) -> dict:
        nest = task.nest
        if nest.winner is not None and task.status == "open":
            site = nest.sites[nest.winner]
            task.status, task.result = "done", site.contents[0][1]
            task.pending.clear()
            task.expired.clear()
            for discoverer in site.discoverers:
                self._learn(discoverer, task.type, True)
            self._record(None, "decided", task.id, key=nest.winner, supporters=len(nest.advocates(nest.winner)))
        self._stop_if_spent(task)
        return {
            "task_id": task.id,
            "status": task.status,
            "committed_to": nest.site_of(agent_id),
            "winner": nest.winner,
        }

    def _task_state(self, task: Task) -> dict:
        state = {
            k: getattr(task, k)
            for k in ("id", "type", "description", "priority", "depends_on", "opened_at", "status", "claimed_by",
                      "result", "pending", "claimed_at", "expired_by", "expired", "trips")
        }
        if task.nest is not None:
            state["nest"] = {"config": asdict(task.nest.config), **task.nest.state()}
        return state

    def _restore(self, saved: dict) -> None:
        for state in saved["tasks"]:
            nest_state = state.pop("nest", None)
            task = Task(**state)
            if nest_state is not None:
                task.nest = NestSiteDecision(Config(**nest_state.pop("config")), self._clock, self._rng)
                task.nest.restore(nest_state)
            self._tasks[task.id] = task
        self._thresholds = saved["thresholds"]
        self._history = saved["history"]
        self._next_id = saved["next_id"]

    def _view(self, task: Task) -> dict:
        return {
            "task_id": task.id,
            "kind": "work",
            "type": task.type,
            "description": task.description,
            "dependency_results": {d: self._tasks[d].result for d in task.depends_on},
        }

    def _decision_view(self, task: Task, action: dict) -> dict:
        view = {
            "task_id": task.id,
            "type": task.type,
            "description": task.description,
            "dependency_results": {d: self._tasks[d].result for d in task.depends_on},
        }
        if action["action"] == "explore":
            view["kind"] = "explore"
            view["instructions"] = (
                "Solve this yourself first: write out your full step-by-step working in your reply, "
                "as you would without any tools. Only when you have finished, call submit_candidate "
                "with your complete solution, a short canonical key for its outcome (e.g. the final "
                "answer) so identical outcomes are recognised, and your honest quality estimate from "
                "0 (certainly wrong) to 1 (certainly right)."
            )
        else:
            view.update(kind="inspect", key=action["key"], candidate=action["content"])
            view["instructions"] = (
                "Check this proposal yourself: work through it step by step in your reply and look "
                "for errors before you decide. Only when you have finished, call assess_candidate "
                "with your honest quality rating from 0 (certainly wrong) to 1 "
                "(certainly right)."
            )
        return view
