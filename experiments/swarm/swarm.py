"""End-to-end test: swarms of real model agents use quorbee on their own, through tool calls.

Each MATH problem is a decision task on its own board, worked by a swarm of agents. Every agent
gets quorbee's tools in the OpenAI format; its calls are run with AgentTools.handle(response,
"openai"), as any user's agent loop would. The model writes its own keys and quality ratings.

The harness looks for tasks itself and calls the model only when an agent has one, each task in a
new conversation: a resting agent costs nothing, as in the simulations (README, "Run agents
without idle calls").

Agents run in rounds (one model call per working agent per round) and start a little apart, as
real agents rarely start at the same moment. The board's clock counts rounds, so results do not
depend on how fast the model answers.

The baseline is a majority vote over independent solutions to the same problems.

    python swarm.py --dry-run     # the whole pipeline with a scripted stand-in model, on a CPU
"""

from __future__ import annotations

import copy
import json
import random
import re
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from grading import extract_answer, same
from quorbee import AgentTools, Board, Config, tool_schemas
from quorbee.tools import parse_arguments

SYSTEM = (
    "You are one agent in a swarm that shares a task board; the other agents are not reachable directly. "
    "You are given one task at a time. Follow its instructions and report with the tool they name. "
    "The tasks are competition math problems. When you solve one, reason step by step and put the final "
    "answer in \\boxed{}; use that final answer, in its simplest form, as the key."
)
REMIND = "You have not reported on your task yet. When you have finished, report with the tool its instructions name."
SOLVE_SYS = "You solve competition math problems. Reason step by step and put the final answer in \\boxed{}."


@dataclass
class Settings:
    agents: int = 5  # per swarm (problem)
    quorum: float = 3
    accept_quality: float = 0.9  # for Qwen2.5-7B, which rates generously; set it relative to the model
    follow_half: float = 8.0
    attrition: float = 0.05  # per round: a dance lasts up to 20 rounds, long enough for every agent to act meanwhile
    stagger: int = 2  # rounds between agents' start
    turns_per_task: int = 4  # model calls before an unfinished task is handed back
    max_turns: int = 16  # model calls per agent
    max_rounds: int = 60
    priority: float = 10.0  # decision tasks are urgent: agents take them almost surely


@dataclass
class Agent:
    swarm: int
    id: str
    tools: AgentTools
    start: int
    messages: list = field(default_factory=list)  # the task in hand; every task starts a new conversation
    finished: list = field(default_factory=list)  # conversations of earlier tasks
    handed_back: int = 0
    turns: int = 0
    done: bool = False
    retired: bool = False  # a conversation of its no longer fit
    tool_calls: int = 0
    tool_errors: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    task_turns: int = 0

    def close(self) -> None:
        """End the conversation about the current task; hand the task back if it is unfinished."""
        for task in [json.loads(self.messages[1]["content"])] if self.messages and self.tools.has_task() else []:
            self.tools.release_task(task["task_id"])
            self.handed_back += 1
        if self.messages:
            self.finished.append(self.messages)
        self.messages, self.task_turns = [], 0


class RoundClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- Qwen / Hermes-style tool calls

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_tool_calls(text: str) -> dict:
    """A raw completion -> an OpenAI Chat Completions message (what vLLM's hermes parser returns)."""
    calls = []
    for i, raw in enumerate(_CALL.findall(text)):
        try:
            data = parse_arguments(raw)
            args = data.get("arguments") or {}
            name, args = data["name"], args if isinstance(args, str) else json.dumps(args)
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            found = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
            name, args = (found.group(1) if found else "invalid"), raw  # quorbee reports the bad JSON to the model
        calls.append({"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}})
    content = text.split("<tool_call>")[0].strip()
    message = {"role": "assistant", "content": content or None}
    if calls:
        message["tool_calls"] = calls
    return message


def for_template(messages: list) -> list:
    """OpenAI-format messages -> what Hugging Face chat templates expect (arguments as dicts)."""
    out = []
    for m in messages:
        if m.get("content") is None:
            m = {**m, "content": ""}
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                try:
                    args = json.loads(c["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = c["function"]["arguments"]
                calls.append({"type": "function", "function": {"name": c["function"]["name"], "arguments": args}})
            m = {**m, "content": m.get("content") or "", "tool_calls": calls}
        out.append(m)
    return out


# ---------------------------------------------------------------- model back ends


def token_batches(lengths: list, indices: list, max_count: int, max_tokens: int) -> list:
    """Split `indices` into batches of similar prompt length, each with at most `max_count`
    prompts and at most `max_tokens` padded prompt tokens (count x longest prompt). Reading a
    prompt needs memory in proportion to the padded tokens, so this, not the count, decides
    whether a batch fits. A prompt longer than `max_tokens` goes alone."""
    batches, current = [], []
    for i in sorted(indices, key=lambda i: lengths[i]):
        if current and (len(current) == max_count or (len(current) + 1) * lengths[i] > max_tokens):
            batches.append(current)
            current = []
        current.append(i)
    return batches + [current] if current else batches


def split_on_failure(run: Callable[[list], None], items: list, failed: Callable[[Exception], bool], give_up: Callable[[Any], None]) -> None:
    """run(items); if it fails with an error `failed` accepts (running out of memory), split the
    batch in half and retry each half, down to single items. An item that fails on its own is
    passed to give_up instead, so one oversized conversation cannot end a run of several hours."""
    try:
        run(items)
    except Exception as e:  # noqa: BLE001 - only errors `failed` accepts are handled
        if not failed(e):
            raise
        if len(items) == 1:
            give_up(items[0])
            return
        half = len(items) // 2
        split_on_failure(run, items[:half], failed, give_up)
        split_on_failure(run, items[half:], failed, give_up)


TOO_LONG = "context too long for this GPU"


class TransformersChat:
    """A local Hugging Face model, answering in the OpenAI Chat Completions shape.

    Every turn may write up to `max_tokens`, as in an ordinary agent loop. Batches are capped at `max_batch_tokens` padded prompt tokens, because conversations
    grow as agents work: 16 prompts of 3000 tokens ran a T4 out of memory.

    Prompts are read in chunks of `prefill_chunk` tokens. With padding, transformers cannot use the
    memory-saving attention kernel for Qwen's grouped heads, so reading a prompt whole needs memory
    growing with its length squared (3.4 GiB for one of about 8000 tokens). A batch that still runs
    out of memory is split and retried; a conversation that does not fit even alone ends that agent,
    as a context limit would (its response carries "error": TOO_LONG).
    """

    def __init__(self, model, tok, max_tokens=1536, temperature=0.7, batch_size=8, max_batch_tokens=12000,
                 prefill_chunk=1024):
        self.model, self.tok = model, tok
        self.max_tokens, self.temperature = max_tokens, temperature
        self.batch_size, self.max_batch_tokens = batch_size, max_batch_tokens
        self.prefill_chunk = prefill_chunk
        self.strip = {t for t in (tok.eos_token, tok.pad_token, "<|im_end|>", "<|endoftext|>") if t}

    def __call__(self, conversations: list, tools: Optional[list]) -> list:
        prompts = [
            self.tok.apply_chat_template(for_template(c), tools=tools, tokenize=False, add_generation_prompt=True)
            for c in conversations
        ]
        lengths = [len(ids) for ids in self.tok(prompts)["input_ids"]]
        out: list = [None] * len(prompts)
        for batch in token_batches(lengths, list(range(len(prompts))), self.batch_size, self.max_batch_tokens):
            split_on_failure(
                lambda idx: self._batch(idx, prompts, tools, out),
                batch,
                self._out_of_memory,
                lambda i: out.__setitem__(i, {"error": TOO_LONG, "usage": {"prompt_tokens": lengths[i], "completion_tokens": 0}}),
            )
        return out

    @staticmethod
    def _out_of_memory(e: Exception) -> bool:
        import torch

        if not isinstance(e, torch.cuda.OutOfMemoryError):
            return False
        torch.cuda.empty_cache()
        return True

    def _batch(self, idx: list, prompts: list, tools: Optional[list], out: list) -> None:
        import torch

        enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.model.device)
        with torch.inference_mode():
            chunking = {"prefill_chunk_size": self.prefill_chunk} if self.prefill_chunk else {}
            gen = self.model.generate(
                **enc, max_new_tokens=self.max_tokens, do_sample=True, temperature=self.temperature,
                top_p=0.95, pad_token_id=self.tok.pad_token_id, **chunking,
            )
        new = gen[:, enc["input_ids"].shape[1]:]
        for row, i in enumerate(idx):
            ids = [t for t in new[row].tolist() if t != self.tok.pad_token_id]
            text = self.tok.decode(ids, skip_special_tokens=False)  # keep <tool_call> tags whatever their status
            for marker in self.strip:
                text = text.replace(marker, "")
            message = parse_tool_calls(text) if tools else {"role": "assistant", "content": text}
            usage = {"prompt_tokens": int(enc["attention_mask"][row].sum()), "completion_tokens": len(ids)}
            out[i] = {"choices": [{"message": message}], "usage": usage}
        del enc, gen, new
        torch.cuda.empty_cache()


BUDGET_SPENT = "budget spent"


class OpenAIChat:
    """Any OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, the OpenAI API, ...).

    `prices` are dollars per (prompt, completion) token, used when the endpoint does not report
    the cost of a call itself, as OpenRouter does. Once `spent` reaches `budget`, no further call
    is started. A call that keeps failing returns {"error": ...} instead of ending the run.
    """

    def __init__(self, client, model, max_tokens=32000, temperature=None, threads=32, budget=None, prices=(0.0, 0.0),
                 retries=4, pause=5.0, **options):
        self.client, self.model, self.threads, self.budget, self.prices = client, model, threads, budget, prices
        self.retries, self.pause = retries, pause
        self.options = {"max_tokens": max_tokens, **({} if temperature is None else {"temperature": temperature}), **options}
        self.spent, self.calls, self.cut_off, self.empty, self.failed = 0.0, 0, 0, 0, 0
        self.last_error = None
        self._lock = threading.Lock()

    def _one(self, messages: list, tools: Optional[list]) -> dict:
        for attempt in range(self.retries):
            if self.budget is not None and self.spent >= self.budget:
                return {"error": BUDGET_SPENT, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, **({"tools": tools} if tools else {}), **self.options
                )
                choice, u = r.choices[0], r.usage
                message = {"content": None, **choice.message.model_dump(exclude_none=True)}
                break
            except Exception as e:  # noqa: BLE001 - rate limits, provider errors, answers without choices
                error = f"{type(e).__name__}: {e}"[:300]
                if getattr(e, "status_code", None) in (400, 401, 402, 403, 404):  # trying again will not help
                    if not self.calls:
                        raise  # nothing has worked yet: a wrong key, model or setting
                    attempt = self.retries
                    break
                time.sleep(self.pause * 2**attempt)
        else:
            attempt = self.retries
        if attempt == self.retries:
            with self._lock:
                self.failed += 1
                self.last_error = error
            return {"error": error, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
        cost = getattr(u, "cost", None)
        if cost is None:
            cost = u.prompt_tokens * self.prices[0] + u.completion_tokens * self.prices[1]
        with self._lock:
            self.spent += cost
            self.calls += 1
            self.cut_off += choice.finish_reason == "length"
            self.empty += not message["content"] and not message.get("tool_calls")
        return {
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "cost": cost},
        }

    def __call__(self, conversations: list, tools: Optional[list]) -> list:
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(lambda m: self._one(m, tools), conversations))


class ScriptedChat:
    """A stand-in model for checking the pipeline without a GPU. It writes Qwen-style raw text
    with <tool_call> tags, so the parser is exercised too; `answers` maps problem -> its options."""

    def __init__(self, answers: dict, seed: int = 0):
        self.answers, self.rng = answers, random.Random(seed)

    def _text(self, messages: list, tools) -> str:
        if not tools:
            return f"Solved. \\boxed{{{self._pick(messages[-1]['content'])}}}"
        if messages[-1]["role"] == "tool":
            return "That did not work; let me think."
        task = json.loads(messages[1]["content"])
        call = lambda name, **a: f'<tool_call>\n{json.dumps({"name": name, "arguments": a})}\n</tool_call>'
        if task["kind"] == "explore":
            answer = self._pick(task["description"])
            if self.rng.random() < 0.05:  # now and then a malformed call, as real models make
                return f"\\boxed{{{answer}}}\n<tool_call>\n{{\"name\": \"submit_candidate\", \"arguments\": {{oops</tool_call>"
            quality = round(self.rng.uniform(0.85, 1.0), 2)
            return f"Work... \\boxed{{{answer}}}\n" + call(
                "submit_candidate", task_id=task["task_id"], content=f"... \\boxed{{{answer}}}", key=answer, quality=quality
            )
        right = task["key"] == self.answers[task["description"]][0]
        quality = round(self.rng.uniform(0.9, 1.0) if right else self.rng.uniform(0.3, 0.95), 2)
        return "Checked.\n" + call("assess_candidate", task_id=task["task_id"], quality=quality)

    def _pick(self, problem: str) -> str:
        options = self.answers[problem]
        return options[0] if self.rng.random() < 0.55 else self.rng.choice(options[1:])

    def __call__(self, conversations: list, tools: Optional[list]) -> list:
        out = []
        for messages in conversations:
            text = self._text(messages, tools)
            message = parse_tool_calls(text) if tools else {"role": "assistant", "content": text}
            usage = {"prompt_tokens": sum(len(str(m.get("content") or "")) // 4 for m in messages), "completion_tokens": len(text) // 4}
            out.append({"choices": [{"message": message}], "usage": usage})
        return out


# ---------------------------------------------------------------- the swarm


def math_key(proposal: dict) -> str:
    """The board's option_key: mathematically equal answers are one option, as in the vote's count."""
    return next((k for k in proposal["known"] if same(proposal["key"], k)), proposal["key"])


@dataclass
class Kit:
    """What a kind of problem needs: the agents' system prompt, their tools and the board's option_key."""

    task_type: str = "math"
    system: str = SYSTEM
    option_key: Callable = math_key
    tools: Callable = lambda board, agent_id, problem: AgentTools(board, agent_id)
    instructions: dict = field(default_factory=dict)  # replaces the board's own by kind, to compare wordings
    content: Optional[str] = None  # replaces the description of submit_candidate's content, likewise
    workers: int = 1  # swarms whose tool calls run at the same time; more than 1 for slow tools

    def schemas(self, specs: list) -> list:
        # the harness looks for tasks itself, so the model does not need claim_next
        specs = copy.deepcopy([spec for spec in specs if spec["name"] != "claim_next"])
        for spec in specs:
            if self.content and spec["name"] == "submit_candidate":
                spec["parameters"]["properties"]["content"]["description"] = self.content
        return tool_schemas("openai", specs)


def run_swarms(problems: list, chat: Callable, settings: Settings, seed: int = 0, log=print, checkpoint=None,
               kit: Optional[Kit] = None) -> list:
    """Run one swarm per problem, all in parallel; return one record per problem."""
    s, kit = settings, kit or Kit()
    clock = RoundClock()
    boards, tasks, agents = [], [], []
    config = Config(quorum=s.quorum, accept_quality=s.accept_quality, follow_half=s.follow_half, attrition=s.attrition)
    for p, problem in enumerate(problems):
        board = Board(config, clock=clock, rng=random.Random(seed * 100_003 + p), option_key=kit.option_key)
        boards.append(board)
        tasks.append(board.post_task(kit.task_type, problem, priority=s.priority, decision=True))
        for a in range(s.agents):
            start = a * s.stagger
            agent = Agent(p, f"agent-{a}", kit.tools(board, f"agent-{a}", problem), start)
            agents.append(agent)
    schemas = kit.schemas(agents[0].tools.specs)

    t0 = time.time()
    for r in range(s.max_rounds):
        clock.t = float(r)
        for agent in agents:  # a decided swarm stops: there is nothing left to do on its board
            if boards[agent.swarm].get_decision(tasks[agent.swarm])["status"] == "done":
                agent.close()
                agent.done = True
        if all(a.done for a in agents):
            break
        for agent in agents:  # looking at the board costs nothing; the model is called only for a task
            if not agent.done and not agent.messages and agent.start <= r:
                task = agent.tools.claim_next()["task"]
                if task is not None:
                    task["instructions"] = kit.instructions.get(task["kind"], task.get("instructions"))
                    agent.messages = [{"role": "system", "content": kit.system}, {"role": "user", "content": json.dumps(task)}]
        active = [a for a in agents if a.messages]
        if not active:
            continue
        responses = chat([a.messages for a in active], schemas)
        turns: dict = {}  # by swarm: agents of one swarm act in order, swarms do not affect each other
        for agent, response in zip(active, responses):
            turns.setdefault(agent.swarm, []).append((agent, response))
        run = lambda swarm: [_turn(agent, response, s) for agent, response in swarm]
        if kit.workers > 1:
            with ThreadPoolExecutor(kit.workers) as pool:
                list(pool.map(run, turns.values()))
        else:
            for swarm in turns.values():
                run(swarm)
        decided = sum(b.get_decision(t)["status"] == "done" for b, t in zip(boards, tasks))
        spent = f", ${sum(a.cost for a in agents):.2f}" if any(a.cost for a in agents) else ""
        log(f"round {r:>2}: {len(active):>4} agents working, {decided}/{len(problems)} decided  ({(time.time() - t0) / 60:.1f} min{spent})")
        if checkpoint:
            checkpoint(_records(problems, boards, tasks, agents))
        if any(response.get("error") == BUDGET_SPENT for response in responses):
            log("stopped: the budget is spent, open swarms stay undecided")
            break
    return _records(problems, boards, tasks, agents)


def _turn(agent: Agent, response: dict, s: Settings) -> None:
    """Carry out what the model answered: run its tool calls, and end its task when it has reported."""
    agent.turns += 1
    agent.task_turns += 1
    agent.prompt_tokens += response["usage"]["prompt_tokens"]
    agent.completion_tokens += response["usage"]["completion_tokens"]
    agent.cost += response["usage"].get("cost", 0.0)
    if response.get("error") == TOO_LONG:
        agent.retired = True
        agent.task_turns = s.turns_per_task  # hand the task back; the next one starts a new conversation
    elif "error" not in response and _says_something(response["choices"][0]["message"]):
        agent.messages.append(response["choices"][0]["message"])
        replies = agent.tools.handle(response, "openai")
        for reply in replies:
            result = json.loads(reply["content"])
            agent.tool_calls += 1
            if "error" in result:
                agent.tool_errors.append(result["error"])
        agent.messages += replies or [{"role": "user", "content": REMIND}]
    agent.done = agent.turns >= s.max_turns
    if agent.done or agent.task_turns >= s.turns_per_task or not agent.tools.has_task():
        agent.close()


def _says_something(message: dict) -> bool:
    """False for an answer with neither text nor tool calls, e.g. when the model spent all its tokens
    on reasoning. APIs reject such a message in a conversation, so the agent is just asked again."""
    return bool((message.get("content") or "").strip() or message.get("tool_calls"))


def _records(problems, boards, tasks, agents) -> list:
    records = []
    for p, (problem, board, task) in enumerate(zip(problems, boards, tasks)):
        mine = [a for a in agents if a.swarm == p]
        records.append(
            {
                "problem": problem,
                "decision": board.get_decision(task),
                "history": board.history(limit=10_000),
                "contents": {key: site.contents[0][1] for key, site in board._tasks[task].nest.sites.items()},
                "agents": [
                    {
                        "id": a.id, "turns": a.turns, "retired": a.retired, "tool_calls": a.tool_calls, "tool_errors": a.tool_errors,
                        "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens, "cost": a.cost,
                        "handed_back": a.handed_back, "conversations": a.finished + ([a.messages] if a.messages else []),
                    }
                    for a in mine
                ],
            }
        )
    return records


def run_vote(problems: list, chat: Callable, n: int, attempts: int = Settings.turns_per_task) -> list:
    """Baseline: n independent solutions per problem, no tools. A solution without a final answer is
    asked for again, as often as an agent in the swarm is, so neither side gains from empty answers."""
    out = [
        {"problem": p, "answers": [None] * n, "failed": 0, "asked_again": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        for p in problems
    ]
    for attempt in range(attempts):
        open_ = [(vote, i) for vote in out for i in range(n) if vote["answers"][i] is None]
        if not open_:
            break
        responses = chat([[{"role": "system", "content": SOLVE_SYS}, {"role": "user", "content": v["problem"]}] for v, _ in open_], None)
        for (vote, i), r in zip(open_, responses):
            vote["asked_again"] += attempt > 0
            vote["failed"] += "error" in r
            if "error" not in r:
                vote["answers"][i] = extract_answer(r["choices"][0]["message"].get("content") or "")
            vote["prompt_tokens"] += r["usage"]["prompt_tokens"]
            vote["completion_tokens"] += r["usage"]["completion_tokens"]
            vote["cost"] += r["usage"].get("cost", 0.0)
        if any(r.get("error") == BUDGET_SPENT for r in responses):
            break
    return out


# ---------------------------------------------------------------- analysis


def _majority(answers: list) -> Optional[str]:
    """Most common answer, equivalent answers counted together (math-verify); ties -> first seen."""
    clusters: list[list] = []
    for a in answers:
        if a is None:
            continue
        for c in clusters:
            if same(a, c[0]):
                c.append(a)
                break
        else:
            clusters.append([a])
    return max(clusters, key=len)[0] if clusters else None


def _early_vote(answers: list, quorum: float) -> tuple[Optional[str], int]:
    """A vote that asks one agent after the other and stops once `quorum` answers agree, as a
    swarm does: the fair comparison for cost. Returns the answer and the solutions used."""
    for used in range(1, len(answers) + 1):
        seen = [a for a in answers[:used] if a is not None]
        if any(sum(same(b, a) for b in seen) >= quorum for a in seen):
            return _majority(seen), used
    return _majority(answers), len(answers)


def _auc(right: list, wrong: list) -> Optional[float]:
    if not right or not wrong:
        return None
    wins = sum((r > w) + 0.5 * (r == w) for r in right for w in wrong)
    return wins / (len(right) * len(wrong))


def analyze(records: list, votes: list, golds: list, settings: Settings) -> tuple[str, dict]:
    n = len(records)
    decided = correct = fallback_correct = fragmented = 0
    calls = prompt = completion = tool_calls = 0
    errors: Counter = Counter()
    quality = {"proposed": ([], []), "assessed": ([], [])}  # (right, wrong)
    first_correct = proposals_n = proposals_correct = inspections_n = retired = handed_back = 0
    cost = 0.0
    reply_chars = []  # reply text written alongside each submit_candidate call
    for rec, gold in zip(records, golds):
        d = rec["decision"]
        if d["status"] == "done":
            decided += 1
            correct += same(d["winner"], gold)
        sites = sorted(d["sites"], key=lambda x: (-x["advocates"], -x["commits"]))
        fallback = d["winner"] if d["status"] == "done" else (sites[0]["key"] if sites else None)
        fallback_correct += same(fallback, gold) if fallback else 0
        keys = [x["key"] for x in d["sites"]]
        fragmented += any(same(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :])
        proposals = [e for e in rec["history"] if e["action"] == "proposed"]
        proposals_n += len(proposals)
        inspections_n += sum(e["action"] == "assessed" for e in rec["history"])
        first_correct += bool(proposals) and same(proposals[0]["key"], gold)
        proposals_correct += sum(bool(e.get("key")) and same(e["key"], gold) for e in proposals)
        for e in rec["history"]:
            if e["action"] in quality and e.get("key") is not None:
                quality[e["action"]][0 if same(e["key"], gold) else 1].append(e["quality"])
        for a in rec["agents"]:
            retired += a.get("retired", False)
            handed_back += a["handed_back"]
            cost += a["cost"]
            for m in (m for conversation in a["conversations"] for m in conversation):
                if m["role"] == "assistant" and any(c["function"]["name"] == "submit_candidate" for c in m.get("tool_calls") or []):
                    reply_chars.append(len((m.get("content") or "").strip()))
            calls += a["turns"]
            prompt += a["prompt_tokens"]
            completion += a["completion_tokens"]
            tool_calls += a["tool_calls"]
            errors.update(re.sub(r"t\d+|'[^']*'", "…", e)[:70] for e in a["tool_errors"])
    vote_correct = sum(bool(_majority(v["answers"])) and same(_majority(v["answers"]), g) for v, g in zip(votes, golds))
    single_correct = sum(bool(v["answers"][0]) and same(v["answers"][0], g) for v, g in zip(votes, golds))
    vote_completion = sum(v["completion_tokens"] for v in votes)
    vote_prompt = sum(v["prompt_tokens"] for v in votes)
    k = len(votes[0]["answers"]) if votes else 0
    early = [_early_vote(v["answers"], settings.quorum) for v in votes]
    early_correct = sum(bool(a) and same(a, g) for (a, _), g in zip(early, golds))
    early_calls = sum(used for _, used in early) / max(n, 1)
    pct = lambda x: 100 * x / n if n else 0.0
    auc_p = _auc(*quality["proposed"])
    auc_a = _auc(*quality["assessed"])
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    fmt = lambda x: "n/a" if x is None else f"{x:.2f}"
    lines = [
        f"{n} problems, swarms of {settings.agents} agents, quorum {settings.quorum}, accept_quality {settings.accept_quality}",
        "",
        f"{'':34}{'correct %':>10}{'model calls':>13}{'generated tok':>15}{'prompt tok':>12}   (per problem)",
        f"{'swarm decision (decided only)':34}{100 * correct / max(decided, 1):>10.1f}",
        f"{'swarm, undecided -> leading option':34}{pct(fallback_correct):>10.1f}{calls / n:>13.1f}{completion / n:>15.0f}{prompt / n:>12.0f}",
        f"{f'majority vote of {k}':34}{pct(vote_correct):>10.1f}{k:>13.1f}{vote_completion / n:>15.0f}{vote_prompt / n:>12.0f}",
        f"{f'vote that stops at {settings.quorum} equal':34}{pct(early_correct):>10.1f}{early_calls:>13.1f}{vote_completion / n / max(k, 1) * early_calls:>15.0f}",
        f"{'single agent':34}{pct(single_correct):>10.1f}{1:>13.1f}{vote_completion / n / max(k, 1):>15.0f}",
        f"{'first proposal in the swarm':34}{pct(first_correct):>10.1f}",
        f"{'all proposals (own solutions)':34}{100 * proposals_correct / max(proposals_n, 1):>10.1f}",
        "",
        f"decided: {pct(decided):.0f} % of swarms within {settings.max_rounds} rounds",
        f"per problem: {proposals_n / max(n, 1):.1f} own solutions proposed, {inspections_n / max(n, 1):.1f} proposals inspected",
        f"submissions with no working in the reply: {sum(c == 0 for c in reply_chars)} of {len(reply_chars)}; "
        f"median reply {statistics.median(reply_chars) if reply_chars else 0:.0f} characters",
        f"tasks handed back unfinished: {handed_back}; agents with a conversation too long for the GPU: {retired}",
        f"cost per problem: swarm ${cost / max(n, 1):.4f}, vote ${sum(v.get('cost', 0.0) for v in votes) / max(n, 1):.4f}",
        f"tool calls: {tool_calls}, of which {sum(errors.values())} returned an error ({100 * sum(errors.values()) / max(tool_calls, 1):.1f} %)",
        *[f"    {c:>4} x {e}" for e, c in errors.most_common(6)],
        f"equivalent answers filed under different keys: {pct(fragmented):.0f} % of swarms",
        "self-reported quality, right vs wrong option:",
        f"    proposing: mean {mean(quality['proposed'][0]):.2f} vs {mean(quality['proposed'][1]):.2f}, AUC {fmt(auc_p)}  "
        f"({len(quality['proposed'][0])} right, {len(quality['proposed'][1])} wrong)",
        f"    checking:  mean {mean(quality['assessed'][0]):.2f} vs {mean(quality['assessed'][1]):.2f}, AUC {fmt(auc_a)}  "
        f"({len(quality['assessed'][0])} right, {len(quality['assessed'][1])} wrong)",
    ]
    summary = {
        "problems": n, "decided_pct": pct(decided), "correct_decided_pct": 100 * correct / max(decided, 1),
        "swarm_correct_pct": pct(fallback_correct), "vote_correct_pct": pct(vote_correct), "early_vote_correct_pct": pct(early_correct), "early_vote_calls": early_calls, "single_correct_pct": pct(single_correct),
        "swarm_calls": calls / n if n else 0, "swarm_completion_tokens": completion / n if n else 0,
        "vote_completion_tokens": vote_completion / n if n else 0, "tool_error_pct": 100 * sum(errors.values()) / max(tool_calls, 1),
        "fragmented_pct": pct(fragmented), "auc_proposed": auc_p, "auc_assessed": auc_a,
        "proposals": proposals_n / max(n, 1), "proposals_correct_pct": 100 * proposals_correct / max(proposals_n, 1),
        "empty_reply_submissions": sum(c == 0 for c in reply_chars), "submissions": len(reply_chars), "inspections": inspections_n / max(n, 1), "retired_agents": retired,
        "handed_back": handed_back, "swarm_cost": cost, "vote_cost": sum(v.get("cost", 0.0) for v in votes),
    }
    return "\n".join(lines), summary


def dry_run(n_problems: int = 30, seed: int = 0) -> str:
    """The full pipeline with ScriptedChat: checks the harness, not any model."""
    rng = random.Random(seed)
    problems = [f"Problem {i}: compute x." for i in range(n_problems)]
    golds = [str(rng.randint(1, 99)) for _ in problems]
    answers = {p: [g] + [str(int(g) + d) for d in (1, 2, 3)] for p, g in zip(problems, golds)}
    chat = ScriptedChat(answers, seed)
    settings = Settings()
    records = run_swarms(problems, chat, settings, seed, log=lambda *_: None)
    votes = run_vote(problems, chat, settings.agents)
    text, _ = analyze(records, votes, golds, settings)
    return text


if __name__ == "__main__":
    import sys

    if "--dry-run" in sys.argv:
        print(dry_run())
    else:
        print(__doc__)
