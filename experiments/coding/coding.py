"""Swarms write programs: does quorbee help where a solution can be checked by running it?

Each problem is a decision task: write a program that reads stdin and prints the answer. Agents
have quorbee's tools and run_code, which runs a program on an input of their choice or on the
problem's example tests. Hidden tests grade the outcome; no agent and no rule ever sees them.

Two programs are the same option when they print the same on the examples and on a few probe
inputs written once per problem by the model. A program that fails an example is no option.

The swarm is compared with independent agents: the same agents with the same tools and
instructions, each alone on its own board. From them come, without further calls: a single agent,
the first agent with a program that passes the examples, and a vote by behaviour. The first of
these with a program that passes is the cheap rule a swarm has to beat.

    python coding.py --dry-run     # the whole pipeline with a scripted stand-in model
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import pickle
import random
import re
import statistics
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import sandbox
from swarm import Kit, Settings, _auc, run_swarms

from quorbee import AgentTools

# ---------------------------------------------------------------- problems


@dataclass(frozen=True)
class Problem:
    id: str
    text: str
    difficulty: str
    examples: tuple  # (stdin, expected stdout)
    hidden: tuple = field(repr=False)


class _NoClasses(pickle.Unpickler):
    """LiveCodeBench packs its hidden tests as a pickled string. Reading a pickle can run code, so
    anything but plain data is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"unexpected {module}.{name}")


def _tests(packed: str) -> list:
    try:
        return json.loads(packed)
    except json.JSONDecodeError:
        data = _NoClasses(io.BytesIO(zlib.decompress(base64.b64decode(packed)))).load()
        return json.loads(data) if isinstance(data, (str, bytes)) else data


def load_livecodebench(path: str, difficulties=("easy", "medium")) -> list:
    """The problems in a LiveCodeBench file whose programs read stdin (the others ask for a function)."""
    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            examples = _tests(row["public_test_cases"])
            if row["difficulty"] not in difficulties or not examples or any(t["testtype"] != "stdin" for t in examples):
                continue
            pairs = lambda tests: tuple((t["input"], t["output"]) for t in tests)
            problems.append(
                Problem(row["question_id"], row["question_content"], row["difficulty"], pairs(examples), pairs(_tests(row["private_test_cases"])))
            )
    return problems


# ---------------------------------------------------------------- running and comparing programs


def program(content: str) -> str:
    """The program in a proposal: its longest code block, or all of it if there is none."""
    blocks = re.findall(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", content or "", re.S)
    return max(blocks, key=len) if blocks else content or ""


def same_output(a: str, b: str) -> bool:
    """Equal word by word; numbers with a decimal point may differ by rounding."""
    x, y = a.split(), b.split()
    return len(x) == len(y) and all(p == q or _close(p, q) for p, q in zip(x, y))


def _close(p: str, q: str) -> bool:
    if "." not in p + q:
        return False
    try:
        return abs(float(p) - float(q)) <= 1e-6 * max(1.0, abs(float(q)))
    except ValueError:
        return False


def passes(code: str, tests) -> bool:
    for given, expected in tests:
        status, out, _ = sandbox.run(code, given)
        if status != "ok" or not same_output(out, expected):
            return False
    return True


def behaviour(code: str, problem: Problem, probes: list) -> Optional[str]:
    """A name for what a program does; None if it fails an example."""
    if not passes(code, problem.examples):
        return None
    seen = [(status, out.split() if status == "ok" else []) for status, out, _ in (sandbox.run(code, p) for p in probes)]
    return "program-" + hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:8]


PROBE = (
    "Here is a programming problem. Write 8 small but varied inputs for it, edge cases included, that respect all "
    "constraints. Reply with a JSON list of 8 strings only, each one complete stdin input.\n\n"
)


def write_probes(problems: list, chat: Callable) -> tuple[list, float]:
    """Inputs to tell programs apart, one model call per problem; no expected outputs. Returns them and the cost."""
    responses = chat([[{"role": "user", "content": PROBE + p.text}] for p in problems], None)
    out = []
    for r in responses:
        text = "" if "error" in r else r["choices"][0]["message"].get("content") or ""
        try:
            found = json.loads(text[text.index("[") : text.rindex("]") + 1])
            out.append([x for x in found if isinstance(x, str)][:8])
        except ValueError:
            out.append([])
    return out, sum(r["usage"].get("cost", 0.0) for r in responses)


# ---------------------------------------------------------------- agents

RUN_CODE = {
    "name": "run_code",
    "description": "Run a Python 3 program. With stdin, returns what it prints for that input. Without stdin, runs the "
    "problem's example tests and returns which ones pass. Use it to test your own program or one you are checking.",
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "the complete program"},
            "stdin": {"type": ["string", "null"], "description": "input of your choice; null = the example tests"},
        },
        "required": ["code", "stdin"],
    },
}


class CodingTools(AgentTools):
    """quorbee's worker tools plus run_code for one problem."""

    specs = [*AgentTools.specs, RUN_CODE]

    def __init__(self, board, agent_id, problem: Problem):
        super().__init__(board, agent_id)
        self.problem = problem

    def run_code(self, code: str, stdin: Optional[str] = None) -> dict:
        code = program(code)
        if stdin is not None:
            status, out, err = sandbox.run(code, str(stdin))
            return {"status": status, "stdout": out[:2000], "stderr": err[-600:]}
        results = []
        for given, expected in self.problem.examples:
            status, out, err = sandbox.run(code, given)
            ok = status == "ok" and same_output(out, expected)
            results.append({"passed": True} if ok else {
                "passed": False, "status": status, "stdin": given[:600], "expected": expected[:600], "stdout": out[:600], "stderr": err[-600:]})
        return {"passed": sum(r["passed"] for r in results), "of": len(results), "results": results}


SYSTEM = (
    "You are one agent in a swarm that shares a task board; the other agents are not reachable directly. "
    "You are given one task at a time. Follow its instructions and report with the tool they name. "
    "The tasks are programming problems. A solution is a complete Python 3 program that reads stdin and prints the "
    "answer; its content must hold the program in one ```python block. Use run_code to test programs, on the "
    "examples and on inputs of your own, before you submit or rate one. A program can pass the examples and still "
    "be wrong or too slow for large inputs. As the key, name the program's approach in a few words."
)
# Candidate for the library: its current wording makes agents write out their working twice, once in the
# reply and once more for the board.
SHORT = {
    "explore": "Solve this yourself first: write out your full step-by-step working in your reply, as you would without any "
    "tools. Only when you have finished, call submit_candidate with the solution itself and no more explanation than "
    "another agent needs to check it, a short canonical key for its outcome (e.g. the final answer) so identical "
    "outcomes are recognised, and your honest quality estimate from 0 (certainly wrong) to 1 (certainly right).",
}
SHORT_CONTENT = "the solution itself, with no more explanation than another agent needs to check it"


def coding_kit(problems: list, probes: list, short: bool = True, workers: int = 8) -> Kit:
    by_text = {p.text: (p, q) for p, q in zip(problems, probes)}
    return Kit(
        task_type="code",
        system=SYSTEM,
        option_key=lambda proposal: behaviour(program(proposal["content"]), *by_text[proposal["description"]]),
        tools=lambda board, agent_id, text: CodingTools(board, agent_id, by_text[text][0]),
        instructions=SHORT if short else {},
        content=SHORT_CONTENT if short else None,
        workers=workers,
    )


def run_alone(problems: list, chat: Callable, settings: Settings, n: int, kit: Kit, seed: int = 0, log=print) -> list:
    """n agents per problem, each alone on its own board. An agent keeps trying until it submits a
    program that passes the examples or its calls run out. Returns n records per problem."""
    alone = Settings(**{**vars(settings), "agents": 1, "quorum": 1, "stagger": 0})
    records = run_swarms([p.text for p in problems for _ in range(n)], chat, alone, seed + 1, log=log, kit=kit)
    return [records[i * n : (i + 1) * n] for i in range(len(problems))]


# ---------------------------------------------------------------- analysis


def _cost(record: dict) -> float:
    return sum(a["cost"] for a in record["agents"])


def _tokens(record: dict) -> int:
    return sum(a["completion_tokens"] for a in record["agents"])


def _choice(record: dict) -> tuple[Optional[str], Optional[str]]:
    """(key, program) a board ended with: its decision, or the option with the most support."""
    d = record["decision"]
    sites = sorted(d["sites"], key=lambda x: (-x["advocates"], -x["commits"]))
    key = d["winner"] if d["status"] == "done" else (sites[0]["key"] if sites else None)
    return key, None if key is None else program(record["contents"][key])


def analyze(problems: list, swarms: list, alone: list, old: list, settings: Settings) -> tuple[str, dict]:
    """`alone`: records of the independent agents per problem. `old`: the same with the library's current wording."""
    n, k = len(problems), len(alone[0])
    swarm = [_choice(r) for r in swarms]
    single = [[_choice(r) for r in rs] for rs in alone]
    before = [[_choice(r) for r in rs] for rs in old]
    offered = [[(key, program(text)) for key, text in r["contents"].items()] for r in swarms]
    # every program is graded once, in parallel
    todo = {(p, c) for p, *groups in zip(problems, *([[x] for x in swarm], single, before, offered)) for g in groups for _, c in g if c}
    with ThreadPoolExecutor(8) as pool:
        graded = dict(zip(todo, pool.map(lambda x: passes(x[1], x[0].examples + x[0].hidden), todo)))
    right = lambda p, choice: bool(choice[1]) and graded[(p, choice[1])]

    rows: dict = {}  # name -> (share right, dollars, tokens, agents used), per problem

    def row(name, chosen, used):
        """used[i]: the independent agents' records this rule needed on problem i"""
        rows[name] = (
            statistics.mean(right(p, c) for p, c in zip(problems, chosen)),
            statistics.mean(sum(map(_cost, rs)) for rs in used),
            statistics.mean(sum(map(_tokens, rs)) for rs in used),
            statistics.mean(map(len, used)),
        )
        return [right(p, c) for p, c in zip(problems, chosen)]

    swarm_right = row("swarm", swarm, [[r] for r in swarms])
    everyone = [(p, c, r) for p, cs, rs in zip(problems, single, alone) for c, r in zip(cs, rs)]
    rows["single agent (mean of all)"] = (
        statistics.mean(right(p, c) for p, c, _ in everyone), statistics.mean(_cost(r) for *_, r in everyone),
        statistics.mean(_tokens(r) for *_, r in everyone), 1.0,
    )
    first = [next((i for i, c in enumerate(cs) if c[1]), k - 1) for cs in single]
    first_right = row("first that passes the examples", [cs[i] for cs, i in zip(single, first)], [rs[: i + 1] for rs, i in zip(alone, first)])
    votes = [_vote(cs, None) for cs in single]
    vote_right = row(f"vote of {k}", [v for v, _ in votes], alone)
    early = [_vote(cs, settings.quorum) for cs in single]
    row(f"vote that stops at {settings.quorum} equal", [v for v, _ in early], [rs[:used] for rs, (_, used) in zip(alone, early)])
    any_right = statistics.mean(any(right(p, c) for c in cs) for p, cs in zip(problems, single))

    checks: dict = {True: [], False: []}
    acts: Counter = Counter()
    for p, r in zip(problems, swarms):
        for e in r["history"]:
            acts[e["action"]] += 1
            acts["unusable"] += e["action"] == "proposed" and e.get("key") is None
            if e["action"] == "assessed":
                checks[bool(graded[(p, program(r["contents"][e["key"]]))])].append(e["quality"])
    agents = [a for r in swarms for a in r["agents"]]
    calls = Counter(c["function"]["name"] for a in agents for m in _messages(a) for c in m.get("tool_calls") or [])
    errors = Counter(re.sub(r"t\d+|'[^']*'", "…", e)[:70] for a in agents for e in a["tool_errors"])
    decided = [r["decision"]["status"] == "done" for r in swarms]
    accepted = lambda qs: sum(q >= settings.accept_quality for q in qs)
    only = lambda a, b: sum(x and not y for x, y in zip(a, b))
    lines = [
        f"{n} problems ({dict(Counter(p.difficulty for p in problems))}), {settings.agents} agents, quorum {settings.quorum}",
        "",
        f"{'':34}{'correct %':>10}{'cost $':>10}{'generated tok':>15}{'agents':>8}   (per problem)",
        *[f"{name:34}{100 * r:>10.1f}{c:>10.4f}{t:>15.0f}{'' if name == 'swarm' else format(used, '.1f'):>8}" for name, (r, c, t, used) in rows.items()],
        f"{'any of the independent agents right':34}{100 * any_right:>9.1f}   (the most any choice among them could reach)",
        "",
        f"swarm right where the vote is wrong: {only(swarm_right, vote_right)}, the reverse: {only(vote_right, swarm_right)}",
        f"swarm right where the first passing program is wrong: {only(swarm_right, first_right)}, the reverse: {only(first_right, swarm_right)}",
        f"decided: {100 * statistics.mean(decided):.0f} % of swarms; right when decided: "
        f"{100 * statistics.mean([x for x, d in zip(swarm_right, decided) if d] or [0]):.0f} %",
        f"per problem: {acts['proposed'] / n:.1f} programs submitted ({acts['unusable'] / n:.1f} failed an example), {acts['assessed'] / n:.1f} checks",
        f"checks: accepted {accepted(checks[True])} of {len(checks[True])} right programs and {accepted(checks[False])} of {len(checks[False])} wrong ones"
        f" (AUC {'n/a' if (auc := _auc(checks[True], checks[False])) is None else format(auc, '.2f')})",
        f"tool calls: {dict(calls)}; {sum(errors.values())} returned an error",
        *[f"    {c:>4} x {e}" for e, c in errors.most_common(5)],
    ]
    summary = {
        "problems": n, **{name: dict(zip(("correct", "cost", "tokens", "agents"), r)) for name, r in rows.items()},
        "graded": [{"problem": p.id, "program": c, "right": ok} for (p, c), ok in graded.items()],
        "any_right": any_right, "decided": statistics.mean(decided), "checks_right": checks[True], "checks_wrong": checks[False],
    }
    if old and old[0]:
        m = len(old[0])
        wording = {}
        for name, choices, records in (("current wording", before, old), ("short wording", [cs[:m] for cs in single], [rs[:m] for rs in alone])):
            wording[name] = {
                "correct": statistics.mean(right(p, c) for p, cs in zip(problems, choices) for c in cs),
                "tokens": statistics.mean(_tokens(r) for rs in records for r in rs),
                "cost": statistics.mean(_cost(r) for rs in records for r in rs),
            }
        summary["wording"] = wording
        lines += ["", f"instructions, single agents ({m} per problem):",
                  *[f"    {name:18}{100 * w['correct']:>6.1f} % correct{w['tokens']:>8.0f} generated tokens   ${w['cost']:.4f}" for name, w in wording.items()]]
    return "\n".join(lines), summary


def _messages(agent: dict) -> list:
    return [m for conversation in agent["conversations"] for m in conversation]


def _vote(choices: list, quorum: Optional[float]) -> tuple[tuple, int]:
    """(choice, agents used): the most common behaviour, ties to the earlier one. With a quorum, agents
    are asked one after the other until that many programs behave alike."""
    for used in range(1, len(choices) + 1):
        seen = [c for c in choices[:used] if c[0] is not None]
        counts = Counter(key for key, _ in seen)
        if used == len(choices) or (quorum is not None and counts and max(counts.values()) >= quorum):
            top = max(counts, key=counts.get) if counts else None
            return next((c for c in seen if c[0] == top), (None, None)), used
    return (None, None), 0


# ---------------------------------------------------------------- dry run


class ScriptedCoder:
    """A stand-in model: writes right programs, programs that pass the examples but are wrong, and
    programs that fail them; tests with run_code; checks proposals by running them on a hard input."""

    RIGHT = "a, b = map(int, input().split())\nprint(a + b)"
    SUBTLE = "a, b = map(int, input().split())\nprint(a + b if a < 50 else a - b)"
    BROKEN = "print(1 / 0)"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, conversations: list, tools: Optional[list]) -> list:
        return [self._answer(m, tools) for m in conversations]

    def _answer(self, messages: list, tools) -> dict:
        usage = {"prompt_tokens": 500, "completion_tokens": 300, "cost": 0.001}
        reply = lambda **m: {"choices": [{"message": {"role": "assistant", "content": None, **m}}], "usage": usage}
        if not tools:
            return reply(content='```json\n["1 2", "60 7", "0 0"]\n```')
        call = lambda name, **a: reply(tool_calls=[{"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}])
        task, last = json.loads(messages[1]["content"]), messages[-1]
        if task["kind"] == "explore":
            if last["role"] != "tool":
                code = self.rng.choices([self.RIGHT, self.SUBTLE, self.BROKEN], [5, 3, 2])[0]
                return call("run_code", code=code, stdin=None)
            code = json.loads(messages[-2]["tool_calls"][0]["function"]["arguments"])["code"]
            return call("submit_candidate", task_id=task["task_id"], content=f"Add them.\n```python\n{code}\n```", key="add", quality=0.95)
        if last["role"] != "tool":
            return call("run_code", code=program(task["candidate"]), stdin="70 1")
        ok = json.loads(last["content"])["stdout"].strip() == "71"
        return call("assess_candidate", task_id=task["task_id"], quality=0.95 if ok else 0.1)


def dry_run(n: int = 10, seed: int = 0) -> str:
    problems = [Problem(f"p{i}", f"Problem {i}: add two numbers.", "easy", (("1 2\n", "3\n"),), (("60 7\n", "67\n"), ("99 1\n", "100"))) for i in range(n)]
    chat, settings = ScriptedCoder(seed), Settings(accept_quality=0.5, turns_per_task=8)
    probes, _ = write_probes(problems, chat)
    kit, quiet = coding_kit(problems, probes), lambda *_: None
    alone = run_alone(problems, chat, settings, 5, kit, seed, quiet)
    old = run_alone(problems, chat, settings, 2, coding_kit(problems, probes, short=False), seed + 1, quiet)
    swarms = run_swarms([p.text for p in problems], chat, settings, seed, log=quiet, kit=kit)
    return analyze(problems, swarms, alone, old, settings)[0]


if __name__ == "__main__":
    import sys

    print(dry_run() if "--dry-run" in sys.argv else __doc__)
