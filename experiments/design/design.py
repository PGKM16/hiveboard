"""Step 1 of docs/plan-open-decisions.md: is there anything for a swarm to gain?

Agents design a policy for a situation (tasks.py) without being able to test it. A simulator they
do not know of (worlds.py) scores every design afterwards. No swarm takes part yet. Two questions:

1. Do independent proposals differ enough for a choice between them to matter?
2. Can agents tell good proposals from bad ones?

The limits for going on were fixed in the plan before the first run; see `verdict`.

    python design.py --dry-run     # the whole pipeline with scripted stand-in models
"""

from __future__ import annotations

import json
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Callable, Optional

import references
import sandbox
from coding import program
from swarm import BUDGET_SPENT
from tasks import TASKS

SEEDS = list(range(16))  # hidden workloads per task, the same for every proposal
GROUP = 5  # proposals to choose from, as many as a swarm has agents
MIN_SPREAD = 0.15  # the best of 5 must beat the average proposal by this much
MIN_SHARE = 0.25  # and choosing by rating must gain at least this share of it

# ---------------------------------------------------------------- scoring

_WORLDS = Path(__file__).with_name("worlds.py").read_text(encoding="utf-8")


def simulate(name: str, source: str, seeds: list, scale: float) -> tuple[Optional[float], str]:
    """(raw result, error) of a policy; exactly one of them is set. Runs in the sandbox."""
    status, out, err = sandbox.run(_WORLDS, json.dumps({"task": name, "source": source, "seeds": seeds, "scale": scale}), 60.0)
    if status == "ok" and out.strip():  # no output: the policy ended the program itself
        return json.loads(out.splitlines()[-1])["raw"], ""
    return None, "it takes too long" if status == "timeout" else (err.strip().splitlines() or ["it ends the program"])[-1]


def check(name: str, source: str) -> Optional[str]:
    """What is wrong with a policy, or None: it is run once on a tiny workload. Says nothing about quality."""
    return simulate(name, source, [1000], 0.05)[1] or None


def score(name: str, source: str) -> float:
    """0 = the standard policy, 1 = the good one, on the same workloads. Kept between -1 and 2, so that a
    single extreme design does not decide an average; a design that fails counts as -1."""
    low, high = (simulate(name, s, SEEDS, 1)[0] for s in (references.standard(name), references.GOOD[name]))
    got, _ = simulate(name, source, SEEDS, 1)
    return -1.0 if got is None else min(2.0, max(-1.0, (got - low) / (high - low)))


# ---------------------------------------------------------------- asking the model

DESIGN = (
    "\n\nWork out your own design first: think through the situation step by step. Then write a short explanation "
    "of why it suits this situation, followed by the complete code in one ```python block."
)
# as an inspecting agent on the board is asked, with the rating in the text instead of a tool call
RATE = (
    "\n\nCheck this proposal yourself: work through it step by step in your reply and look for errors before you "
    "decide. Judge how well the design will reach the goal in this situation. When you have finished, end with a "
    "line \"RATING: x\", your honest quality rating from 0 (certainly bad) to 1 (certainly very good)."
)
PICK = (
    "\n\nCompare these proposals: work through them step by step in your reply and look for errors before you "
    "decide. Which one will reach the goal best in this situation? When you have finished, end with a line "
    "\"CHOICE: n\", the number of the proposal."
)


def _text(response: dict) -> str:
    return "" if "error" in response else response["choices"][0]["message"].get("content") or ""


def _cost(responses: list) -> float:
    return sum(r["usage"].get("cost", 0.0) for r in responses)


def propose(chat: Callable, names: list, n: int, attempts: int = 3, log=print) -> tuple[list, float]:
    """n independent proposals per task. A policy that fails on the tiny workload goes back to its author
    with the error, as a board's option_key would do; after `attempts` it is dropped."""
    items = [{"task": name, "conversation": [{"role": "user", "content": TASKS[name] + DESIGN}], "text": None, "rejected": []}
             for name in names for _ in range(n)]
    cost = 0.0
    for attempt in range(attempts):
        open_ = [i for i in items if i["text"] is None]
        if not open_:
            break
        responses = chat([i["conversation"] for i in open_], None)
        cost += _cost(responses)
        texts = [_text(r) for r in responses]
        with ThreadPoolExecutor(8) as pool:
            errors = list(pool.map(lambda x: check(x[0]["task"], program(x[1])) if x[1] else "empty answer", zip(open_, texts)))
        for item, text, error in zip(open_, texts, errors):
            if error is None:
                item["text"] = text
            else:
                item["rejected"].append(error)
                if text:
                    item["conversation"] += [{"role": "assistant", "content": text}, {
                        "role": "user", "content": f"Your design was rejected because it does not run: {error}\nFix it and write the explanation and the complete code again."}]
        log(f"attempt {attempt + 1}: {sum(i['text'] is not None for i in items)}/{len(items)} designs run  (${cost:.2f})")
        if any(r.get("error") == BUDGET_SPENT for r in responses):
            log("stopped: the budget is spent")
            break
    return [i for i in items if i["text"]], cost


def _last(pattern: str, text: str) -> Optional[str]:
    found = re.findall(pattern, text.replace("*", ""), re.I)
    return found[-1] if found else None


def rate(chat: Callable, proposals: list, n: int = 3) -> float:
    """n fresh agents rate each proposal, each seeing the task and this one proposal. Returns the cost."""
    prompts = [[{"role": "user", "content": f"{TASKS[p['task']]}\n\nAnother agent proposes:\n\n{p['text']}{RATE}"}] for p in proposals for _ in range(n)]
    responses = chat(prompts, None)
    values = [_last(r"RATING:\s*([01](?:\.\d+)?|\.\d+)", _text(r)) for r in responses]
    for i, p in enumerate(proposals):
        p["ratings"] = [None if v is None else min(1.0, float(v)) for v in values[i * n : (i + 1) * n]]
        p["checks"] = [_text(r) for r in responses[i * n : (i + 1) * n]]
    return _cost(responses)


def pick(chat: Callable, proposals: list, seed: int = 0) -> tuple[list, float]:
    """One agent reads 5 proposals and picks. Each task's proposals are split into fives, each read in two orders."""
    rng, groups = random.Random(seed), []
    for name in dict.fromkeys(p["task"] for p in proposals):
        mine = [i for i, p in enumerate(proposals) if p["task"] == name]
        rng.shuffle(mine)
        for k in range(0, len(mine) - GROUP + 1, GROUP):
            group = mine[k : k + GROUP]
            groups += [group, group[::-1]]
    listed = lambda g: "\n\n".join(f"=== Proposal {i} ===\n{proposals[j]['text']}" for i, j in enumerate(g, 1))
    responses = chat([[{"role": "user", "content": f"{TASKS[proposals[g[0]]['task']]}\n\nOther agents propose:\n\n{listed(g)}{PICK}"}] for g in groups], None)
    out = []
    for group, r in zip(groups, responses):
        n = _last(r"CHOICE:\s*(?:Proposal\s*)?(\d+)", _text(r))
        out.append({"group": group, "choice": group[int(n) - 1] if n and 1 <= int(n) <= len(group) else None, "text": _text(r)})
    return out, _cost(responses)


def grade(proposals: list) -> None:
    with ThreadPoolExecutor(8) as pool:
        for p, s in zip(proposals, pool.map(lambda p: score(p["task"], program(p["text"])), proposals)):
            p["score"] = s


# ---------------------------------------------------------------- analysis


def _chosen(scores: list, ratings: list) -> float:
    """Expected score when the highest rating wins and ties are broken by chance. No rating = never first."""
    ratings = [-1.0 if r is None else r for r in ratings]
    return statistics.mean(s for s, r in zip(scores, ratings) if r == max(ratings))


def per_task(proposals: list) -> dict:
    """For each task, averaged over every possible group of 5: the average proposal, the best one, and the
    one chosen by a single rating each."""
    out = {}
    for name in dict.fromkeys(p["task"] for p in proposals):
        mine = [p for p in proposals if p["task"] == name]
        groups = list(combinations(mine, min(GROUP, len(mine))))
        rounds = range(len(mine[0]["ratings"]))
        scores = [[p["score"] for p in g] for g in groups]
        out[name] = {
            "n": len(mine),
            "average": statistics.mean(p["score"] for p in mine),
            "best": statistics.mean(map(max, scores)),
            "by_rating": statistics.mean(_chosen(s, [p["ratings"][k] for p in g]) for g, s in zip(groups, scores) for k in rounds),
        }
    return out


def interval(values: list, seed: int = 0, draws: int = 10_000) -> tuple[float, float]:
    """95 % bootstrap interval of the mean; the unit is the task."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def verdict(tasks: dict) -> dict:
    spread = statistics.mean(t["best"] - t["average"] for t in tasks.values())
    gains = [t["by_rating"] - t["average"] for t in tasks.values()]
    gain, (low, high) = statistics.mean(gains), interval(gains)
    return {"spread": spread, "gain": gain, "interval": [low, high],
            "enough_spread": spread >= MIN_SPREAD, "can_tell": gain >= MIN_SHARE * spread and low > 0}


def analyze(proposals: list, picks: list, asked: int) -> tuple[str, dict]:
    tasks = per_task(proposals)
    v = verdict(tasks)
    go = v["enough_spread"] and v["can_tell"]
    whole = len(proposals) >= 0.8 * asked and sum(r is None for p in proposals for r in p["ratings"]) <= 0.05 * sum(len(p["ratings"]) for p in proposals)
    yes = lambda x: "yes" if x else "NO"
    ratings = [r for p in proposals for r in p["ratings"] if r is not None]
    missing = sum(r is None for p in proposals for r in p["ratings"])
    # of two clearly different proposals for one task, how often does the better one get the higher rating?
    wins = [(a > b) + 0.5 * (a == b)
            for name in tasks for p, q in combinations([p for p in proposals if p["task"] == name], 2) if abs(p["score"] - q["score"]) > 0.1
            for a, b in zip(*((p["ratings"], q["ratings"]) if p["score"] > q["score"] else (q["ratings"], p["ratings"]))) if None not in (a, b)]
    s = [p["score"] for p in proposals]
    lines = [
        f"{len(proposals)} of {asked} designs run, {len(tasks)} tasks, {len(ratings)} ratings ({missing} missing)",
        "score: 0 = simple standard policy, 1 = good policy written by hand",
        "",
        f"{'situation':18}{'designs':>8}{'average':>9}{'best of 5':>11}{'chosen by rating':>18}",
        *[f"{name:18}{t['n']:>8}{t['average']:>9.2f}{t['best']:>11.2f}{t['by_rating']:>18.2f}" for name, t in tasks.items()],
        f"{'mean':18}{'':8}" + "".join(f"{statistics.mean(t[k] for t in tasks.values()):>{w}.2f}" for k, w in (("average", 9), ("best", 11), ("by_rating", 18))),
        "",
        f"designs worse than the standard: {100 * statistics.mean(x < -0.02 for x in s):.0f} %, about as good as the one written by hand or better: {100 * statistics.mean(x >= 0.9 for x in s):.0f} %",
        f"ratings of 0.9 or more: {100 * statistics.mean(r >= 0.9 for r in ratings or [0]):.0f} %; the better of two clearly different designs gets the higher rating in "
        f"{100 * statistics.mean(wins or [0.5]):.0f} % of cases (50 % = chance)",
    ]
    summary = {"tasks": tasks, "verdict": v, "complete": whole, "go": go and whole, "pairs_right": statistics.mean(wins or [0.5]), "missing_ratings": missing}
    done = [p for p in picks if p["choice"] is not None]
    if done:
        gains: dict = {}
        for p in done:
            group = [proposals[i]["score"] for i in p["group"]]
            gains.setdefault(proposals[p["group"][0]]["task"], []).append((proposals[p["choice"]]["score"] - statistics.mean(group), max(group) - statistics.mean(group)))
        mean = [statistics.mean(statistics.mean(g[k] for g in gs) for gs in gains.values()) for k in (0, 1)]
        low, high = interval([statistics.mean(g[0] for g in gs) for gs in gains.values()])
        summary["one_picks"] = {"gain": mean[0], "possible": mean[1], "interval": [low, high]}
        lines += ["", f"for information, one agent reads all 5 and picks: gains {mean[0]:+.2f} (95 % interval {low:+.2f} to {high:+.2f}) of a possible {mean[1]:+.2f}"]
    lines += [
        "",
        f"1. Do proposals differ enough?  best of 5 beats the average by {v['spread']:.2f}, needed {MIN_SPREAD}:  {yes(v['enough_spread'])}",
        f"2. Can agents tell?  choosing by rating gains {v['gain']:+.2f} (95 % interval {v['interval'][0]:+.2f} to {v['interval'][1]:+.2f}), "
        f"needed {MIN_SHARE * v['spread']:.2f} and an interval above 0:  {yes(v['can_tell'])}",
        "INCOMPLETE: too many designs or ratings are missing to decide" if not whole else "GO: build step 2" if go else "STOP: no swarm could help here (see the plan)",
    ]
    return "\n".join(lines), summary


# ---------------------------------------------------------------- dry run


class ScriptedDesigner:
    """Writes the good policy, the standard one or one that crashes; as a judge it recognises the good one
    (skill 1) or guesses (skill 0)."""

    def __init__(self, seed: int = 0, skill: float = 1.0):
        self.rng, self.skill = random.Random(seed), skill

    def __call__(self, conversations: list, tools) -> list:
        return [{"choices": [{"message": {"role": "assistant", "content": self.answer(c)}}], "usage": {"prompt_tokens": 900, "completion_tokens": 500, "cost": 0.0004}}
                for c in conversations]

    def answer(self, conversation: list) -> str:
        text = conversation[0]["content"]
        name = next(n for n, t in TASKS.items() if text.startswith(t))
        good = references.GOOD[name].strip()
        if text.endswith(DESIGN):
            code = self.rng.choice([good, references.standard(name).strip(), "def policy(*a):\n    return 1 / 0"])
            return f"Because.\n```python\n{code}\n```"
        sure = self.rng.random() < self.skill
        if text.endswith(RATE):
            return f"Hm.\n**RATING: {(0.9 if good in text else 0.6) if sure else round(self.rng.random(), 1)}**"
        right = [i for i, part in enumerate(text.split("=== Proposal ")[1:], 1) if good in part]
        return f"CHOICE: {self.rng.choice(right) if right and sure else self.rng.randint(1, GROUP)}"


def experiment(chat: Callable, names: list, n: int, ratings: int = 3, seed: int = 0, log=print, save=lambda *_: None) -> tuple[str, dict]:
    """All of step 1 for one model. `save(proposals, picks)` is called after every paid stage."""
    proposals, cost = propose(chat, names, n, log=log)
    save(proposals, [])
    costs = {"designs": cost, "ratings": rate(chat, proposals, ratings)}
    save(proposals, [])
    log(f"rated  (${sum(costs.values()):.2f})")
    picks, costs["picks"] = pick(chat, proposals, seed)
    log(f"picked  (${sum(costs.values()):.2f})")
    grade(proposals)
    save(proposals, picks)
    text, summary = analyze(proposals, picks, len(names) * n)
    return text, {**summary, "costs": costs}


def dry_run(names: Optional[list] = None) -> str:
    names, quiet = names or list(TASKS), lambda *_: None
    able, able_summary = experiment(ScriptedDesigner(1), names, 6, log=quiet)
    _, blind_summary = experiment(ScriptedDesigner(2, skill=0), names, 6, log=quiet)
    assert able_summary["go"] and not blind_summary["go"], (able_summary["verdict"], blind_summary["verdict"])
    return able + "\n\nwith judges that guess: STOP, as it should be"


if __name__ == "__main__":
    import sys

    print(dry_run() if "--dry-run" in sys.argv else __doc__)
