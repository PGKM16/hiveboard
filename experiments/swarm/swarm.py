"""End-to-end test: swarms of real model agents use quorbee on their own, through tool calls.

Each MATH problem is a decision task on its own board, worked by a swarm of agents. Every agent
is one conversation with the model, which gets quorbee's tools in the OpenAI format and decides
itself what to call; its calls are run with AgentTools.handle(response, "openai"), as any user's
agent loop would. Nothing is forced: the model writes its own keys and quality ratings.

Agents run in rounds (one model turn per active agent per round, batched on the GPU) and start a
little apart, as real agents rarely start at the same moment. The board's clock counts rounds, so
results do not depend on how fast the hardware is. An agent that ends its turn without calling a
tool sleeps for a few rounds and is then asked to check the board again, as an agent runner would.

The baseline is a majority vote over independent solutions to the same problems.

    python swarm.py --dry-run     # the whole pipeline with a scripted stand-in model, on a CPU
"""

from __future__ import annotations

import json
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from grading import extract_answer, same
from quorbee import AgentTools, Board, Config
from quorbee.mcp import WORKER_INSTRUCTIONS

SYSTEM = (
    WORKER_INSTRUCTIONS
    + " The tasks are competition math problems. When you solve one, reason step by step and put the final "
    "answer in \\boxed{}; use that final answer, in its simplest form, as the key."
)
START = "Work on the shared board: call claim_next and follow the task you get."
WAKE = "Some time has passed. Call claim_next to check the board again."
SOLVE_SYS = "You solve competition math problems. Reason step by step and put the final answer in \\boxed{}."


@dataclass
class Settings:
    agents: int = 5  # per swarm (problem)
    quorum: float = 3
    accept_quality: float = 0.9  # Qwen2.5-7B rates generously; 0.9 separated right from wrong in calibration
    follow_half: float = 8.0
    attrition: float = 0.05  # per round. An agent acts about every 5 rounds (claim, answer, pause, wake), so dances
    #                          fade by 0.25 per agent cycle, the pace calibrated in sim/coordination_sim.py
    stagger: int = 2  # rounds between agents' start
    sleep: int = 2  # rounds an agent waits after ending its turn without a tool call
    max_turns: int = 16  # per agent
    max_rounds: int = 60
    priority: float = 10.0  # decision tasks are urgent: agents take them almost surely


@dataclass
class Agent:
    swarm: int
    id: str
    tools: AgentTools
    start: int
    messages: list = field(default_factory=list)
    wake_at: int = 0
    turns: int = 0
    done: bool = False
    retired: bool = False  # stopped because its conversation no longer fit
    tool_calls: int = 0
    tool_errors: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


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
            data = json.loads(raw)
            name, args = data["name"], json.dumps(data.get("arguments") or {})
        except (json.JSONDecodeError, KeyError, TypeError):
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


def needs_long_answer(messages: list, tools: Optional[list]) -> bool:
    """True when the model is to solve or check a problem: always without tools, and with tools
    right after claim_next handed the agent an explore or inspect task."""
    if not tools:
        return True
    last = messages[-1]
    if last["role"] != "tool":
        return False
    try:
        task = json.loads(last["content"]).get("task")
    except (json.JSONDecodeError, AttributeError):
        return False
    return bool(task) and task.get("kind") in ("explore", "inspect")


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

    Turns that solve or check a problem get `long_tokens`; every other turn (claiming, waiting)
    gets `short_tokens` and larger batches, so quick turns never wait for a long solution.
    Batches are also capped at `max_batch_tokens` padded prompt tokens, because conversations
    grow as agents work: 16 prompts of 3000 tokens ran a T4 out of memory.

    Prompts are read in chunks of `prefill_chunk` tokens. With padding, transformers cannot use the
    memory-saving attention kernel for Qwen's grouped heads, so reading a prompt whole needs memory
    growing with its length squared (3.4 GiB for one of about 8000 tokens). A batch that still runs
    out of memory is split and retried; a conversation that does not fit even alone ends that agent,
    as a context limit would (its response carries "error": TOO_LONG).
    """

    def __init__(self, model, tok, long_tokens=1536, short_tokens=256, temperature=0.7, batch_size=8, short_batch_size=32,
                 max_batch_tokens=12000, prefill_chunk=1024):
        self.model, self.tok = model, tok
        self.long_tokens, self.short_tokens, self.temperature = long_tokens, short_tokens, temperature
        self.batch_size, self.short_batch_size, self.max_batch_tokens = batch_size, short_batch_size, max_batch_tokens
        self.prefill_chunk = prefill_chunk
        self.strip = {t for t in (tok.eos_token, tok.pad_token, "<|im_end|>", "<|endoftext|>") if t}

    def __call__(self, conversations: list, tools: Optional[list]) -> list:
        prompts = [
            self.tok.apply_chat_template(for_template(c), tools=tools, tokenize=False, add_generation_prompt=True)
            for c in conversations
        ]
        long = [needs_long_answer(c, tools) for c in conversations]
        lengths = [len(ids) for ids in self.tok(prompts)["input_ids"]]
        out: list = [None] * len(prompts)
        for is_long, tokens, size in ((True, self.long_tokens, self.batch_size), (False, self.short_tokens, self.short_batch_size)):
            group = [i for i in range(len(prompts)) if long[i] == is_long]
            for batch in token_batches(lengths, group, size, self.max_batch_tokens):
                split_on_failure(
                    lambda idx: self._batch(idx, prompts, tokens, tools, out),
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

    def _batch(self, idx: list, prompts: list, max_new_tokens: int, tools: Optional[list], out: list) -> None:
        import torch

        enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.model.device)
        with torch.inference_mode():
            chunking = {"prefill_chunk_size": self.prefill_chunk} if self.prefill_chunk else {}
            gen = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=self.temperature,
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


class OpenAIChat:
    """Any OpenAI-compatible endpoint (vLLM, Ollama, OpenRouter, the OpenAI API, ...)."""

    def __init__(self, client, model, max_tokens=1536, temperature=0.7, threads=16):
        self.client, self.model = client, model
        self.max_tokens, self.temperature, self.threads = max_tokens, temperature, threads

    def __call__(self, conversations: list, tools: Optional[list]) -> list:
        from concurrent.futures import ThreadPoolExecutor

        def one(messages):
            extra = {"tools": tools} if tools else {}
            r = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=self.max_tokens, temperature=self.temperature, **extra
            )
            message = r.choices[0].message.model_dump(exclude_none=True)
            usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
            return {"choices": [{"message": message}], "usage": usage}

        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(one, conversations))


class ScriptedChat:
    """A stand-in model for checking the pipeline without a GPU. It writes Qwen-style raw text
    with <tool_call> tags, so the parser is exercised too; `answers` maps problem -> its options."""

    def __init__(self, answers: dict, seed: int = 0):
        self.answers, self.rng = answers, random.Random(seed)

    def _text(self, messages: list, tools) -> str:
        if not tools:
            return f"Solved. \\boxed{{{self._pick(messages[-1]['content'])}}}"
        last = messages[-1]
        result = json.loads(last["content"]) if last["role"] == "tool" else None
        task = (result or {}).get("task") if result and "task" in result else None
        call = lambda name, **a: f'<tool_call>\n{json.dumps({"name": name, "arguments": a})}\n</tool_call>'
        if last["role"] == "user" or (result is not None and "task" not in result and "error" not in result):
            return call("claim_next") if last["role"] == "user" else "Done for now."
        if result is not None and "error" in result:
            return "That did not work; I will wait."
        if task is None:
            return "Nothing for me right now."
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
        return "Checked.\n" + call("assess_candidate", task_id=task["task_id"], key=task["key"], quality=quality)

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


def run_swarms(problems: list, chat: Callable, settings: Settings, seed: int = 0, log=print, checkpoint=None) -> list:
    """Run one swarm per problem, all in parallel; return one record per problem."""
    s = settings
    clock = RoundClock()
    boards, tasks, agents = [], [], []
    config = Config(quorum=s.quorum, accept_quality=s.accept_quality, follow_half=s.follow_half, attrition=s.attrition)
    for p, problem in enumerate(problems):
        board = Board(config, clock=clock, rng=random.Random(seed * 100_003 + p))
        boards.append(board)
        tasks.append(board.post_task("math", problem, priority=s.priority, decision=True))
        for a in range(s.agents):
            start = a * s.stagger
            agent = Agent(p, f"agent-{a}", AgentTools(board, f"agent-{a}"), start, wake_at=start)
            agent.messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": START}]
            agents.append(agent)
    schemas = agents[0].tools.schemas("openai")

    t0 = time.time()
    for r in range(s.max_rounds):
        clock.t = float(r)
        for agent in agents:  # a decided swarm stops: its agents would only get {"task": null}
            if boards[agent.swarm].get_decision(tasks[agent.swarm])["status"] == "done":
                agent.done = True
        active = [a for a in agents if not a.done and a.wake_at <= r]
        if not any(not a.done for a in agents):
            break
        if not active:
            continue
        responses = chat([a.messages for a in active], schemas)
        for agent, response in zip(active, responses):
            if response.get("error") == TOO_LONG:  # its conversation outgrew the GPU: retire it, as a context limit would
                agent.done = agent.retired = True
                continue
            message = response["choices"][0]["message"]
            agent.messages.append(message)
            agent.turns += 1
            agent.prompt_tokens += response["usage"]["prompt_tokens"]
            agent.completion_tokens += response["usage"]["completion_tokens"]
            replies = agent.tools.handle(response, "openai")
            for reply in replies:
                result = json.loads(reply["content"])
                agent.tool_calls += 1
                if "error" in result:
                    agent.tool_errors.append(result["error"])
            agent.messages += replies
            if agent.turns >= s.max_turns:
                agent.done = True
            elif not replies:  # ended its turn: wait, then look at the board again
                agent.wake_at = r + 1 + s.sleep
                agent.messages.append({"role": "user", "content": WAKE})
        decided = sum(b.get_decision(t)["status"] == "done" for b, t in zip(boards, tasks))
        log(f"round {r:>2}: {len(active):>4} agents active, {decided}/{len(problems)} decided  ({(time.time() - t0) / 60:.1f} min)")
        if checkpoint:
            checkpoint(_records(problems, boards, tasks, agents))
    return _records(problems, boards, tasks, agents)


def _records(problems, boards, tasks, agents) -> list:
    records = []
    for p, (problem, board, task) in enumerate(zip(problems, boards, tasks)):
        mine = [a for a in agents if a.swarm == p]
        records.append(
            {
                "problem": problem,
                "decision": board.get_decision(task),
                "history": board.history(limit=10_000),
                "agents": [
                    {
                        "id": a.id, "turns": a.turns, "retired": a.retired, "tool_calls": a.tool_calls, "tool_errors": a.tool_errors,
                        "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens, "messages": a.messages,
                    }
                    for a in mine
                ],
            }
        )
    return records


def run_vote(problems: list, chat: Callable, n: int) -> list:
    """Baseline: n independent solutions per problem, no tools."""
    conversations = [[{"role": "system", "content": SOLVE_SYS}, {"role": "user", "content": p}] for p in problems for _ in range(n)]
    responses = chat(conversations, None)
    out = []
    for i, problem in enumerate(problems):
        rs = responses[i * n : (i + 1) * n]
        out.append(
            {
                "problem": problem,
                "answers": [None if "error" in r else extract_answer(r["choices"][0]["message"]["content"] or "") for r in rs],
                "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in rs),
                "completion_tokens": sum(r["usage"]["completion_tokens"] for r in rs),
            }
        )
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
    first_correct = proposals_n = proposals_correct = inspections_n = retired = 0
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
            for m in a.get("messages", []):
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
        f"{'single agent':34}{pct(single_correct):>10.1f}{1:>13.1f}{vote_completion / n / max(k, 1):>15.0f}",
        f"{'first proposal in the swarm':34}{pct(first_correct):>10.1f}",
        f"{'all proposals (own solutions)':34}{100 * proposals_correct / max(proposals_n, 1):>10.1f}",
        "",
        f"decided: {pct(decided):.0f} % of swarms within {settings.max_rounds} rounds",
        f"per problem: {proposals_n / max(n, 1):.1f} own solutions proposed, {inspections_n / max(n, 1):.1f} proposals inspected",
        f"submissions with no working in the reply: {sum(c == 0 for c in reply_chars)} of {len(reply_chars)}; "
        f"median reply {statistics.median(reply_chars) if reply_chars else 0:.0f} characters",
        f"agents retired because their conversation no longer fit on the GPU: {retired}",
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
        "swarm_correct_pct": pct(fallback_correct), "vote_correct_pct": pct(vote_correct), "single_correct_pct": pct(single_correct),
        "swarm_calls": calls / n if n else 0, "swarm_completion_tokens": completion / n if n else 0,
        "vote_completion_tokens": vote_completion / n if n else 0, "tool_error_pct": 100 * sum(errors.values()) / max(tool_calls, 1),
        "fragmented_pct": pct(fragmented), "auc_proposed": auc_p, "auc_assessed": auc_a,
        "proposals": proposals_n / max(n, 1), "proposals_correct_pct": 100 * proposals_correct / max(proposals_n, 1),
        "empty_reply_submissions": sum(c == 0 for c in reply_chars), "submissions": len(reply_chars), "inspections": inspections_n / max(n, 1), "retired_agents": retired,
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
