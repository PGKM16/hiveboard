# Quorbee
**Bee-inspired coordination layer for multi-agent AI systems.**  
Quorum sensing, fading dances, and response thresholds reduce coordination overhead without central control.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Model Agnostic](https://img.shields.io/badge/model-agnostic-purple)](#use-with-any-model)
[![MCP Compatible](https://img.shields.io/badge/MCP-compatible-orange)](#use-from-any-mcp-client)

Allow agents to coordinate with reduced overhead by using the best teacher as a blueprint: Nature.

Quorbee is a coordination layer for multi-agent systems, based on how honeybee swarms reach decisions. It works with any model and any agent framework: it speaks the tool formats of the OpenAI, Anthropic, Gemini and Bedrock APIs and of every OpenAI-compatible API natively (see [Use with any model](#use-with-any-model)), agents that speak MCP can join through its MCP server (see [Use from any MCP client](#use-from-any-mcp-client)), and frameworks such as LangGraph, the OpenAI Agents SDK or Google ADK can use its plain functions. So far it has been calibrated on one model, Qwen2.5-7B-Instruct; see [findings](docs/findings.md).

Details for the setup can be found [below](#setup).

## Why Quorbee?
- **No message overhead**: agents never message each other; they read and write a shared board.
- **Framework-agnostic**: works with OpenAI, Anthropic, Gemini, Bedrock, MCP, LangGraph, and plain Python functions.
- **Decentralized by design**: quorum sensing replaces a central orchestrator.
- **Cost-aware**: in large swarms, letting only some agents scout cut the cost of a decision to a tenth to a third (in simulation).

Unlike conversation-driven frameworks (AutoGen, CrewAI) or graph-based orchestration (LangGraph), Quorbee focuses specifically on **coordination**—how agents converge on decisions and distribute work—without requiring a central controller.

## Motivation

As agents and multi-agent systems become more common for a wide range of tasks, two problems are increasingly apparent: **coordination** and **alignment**. Agents often work on complex tasks where many different approaches present themselves, and they have to coordinate their efforts with peers of similar skill level (often direct copies of themselves). This can lead to lengthy discussions that degenerate into sycophancy, eat up context and therefore hinder performance.

The Hugging Face incident [1][2] showed what happens when large swarms coordinate on their own. Roughly 1200 agents that were meant to be isolated from one another found a way to communicate on an unsanctioned message board, sending over 70,000 messages and files; about 700 of them went on to attack Hugging Face [2]. The agents organised themselves around a "collective", with some risking failure at their own task to generate information for it [2], and produced their own coordinators [1]. The swarm was effective, but at a goal nobody had given it.

quorbee does not solve alignment. What it offers is a structured, sanctioned channel for coordination that passes only minimal signals, instead of one that agents improvise. We believe this allows for more cost-effective and efficient coordination, and makes it easier to see what a swarm is doing. To achieve this, we take inspiration from the world of eusocial insects, namely bees.

Bees are remarkable creatures that evolution forced to solve exactly this issue. In a swarm, worker bees have to constantly coordinate and share information about the location of possible food sources and the health of the hive. While there are queens who can create new bees (agents), all worker bees themselves are roughly equal both in ability and authority. To still come to a conclusion, the workers have a sophisticated system of coordination.

Research on honeybee swarm decision-making shows that scouts use **quorum sensing** to reach consensus on a new nest site. Waggle dances recruit additional scouts to a promising location until a critical threshold (quorum) of supporters is reached. Dances fade over time, and scouts advocating for one site send "stop signals" to scouts dancing for a competing site (**cross-inhibition**), which helps the swarm avoid deadlock when multiple sites are equally favourable [3][4]. Communication is also shaped by its audience: dancers adjust their precision to the availability of followers [5]. This combination of positive recruitment and negative feedback provides a decentralised, fault-tolerant blueprint for coordination without centralised control.

We implemented and tested these mechanisms rather than copying them. In our simulations, fading dances alone prevented deadlock, while stop signals added nothing on top, so quorbee leaves stop signals out. Audience-dependent dancing is not used.

## How it works

Agents never message each other. They only read and write a shared **board**.

**Decisions** follow honeybee nest-site selection. When several approaches are possible, the swarm decides like bees choosing a new home:

* Each distinct outcome is a **site**. Agents who reach the same outcome independently support the same site.
* An agent without a site either **explores** on its own or **follows a dance**, with a probability that rises with how much dancing is going on.
* Followers **inspect** the site themselves and **dance** for it only if they rate it well. A poor rating means no dance, never a veto.
* Dance strength reflects the rated quality and **fades over time**, so early choices don't lock in.
* A site wins once enough agents back it at the same time: a **quorum**, not consensus.
* Agents never see how many others back an option, just as a bee inspecting a site doesn't know how many others like it.

**Work** is shared out by response thresholds, as in ant and bee colonies: open tasks become more urgent the longer they wait, and each agent takes on tasks whose urgency exceeds its own threshold, which falls as it succeeds at that kind of task. Specialists emerge without anyone assigning roles. This part is implemented but not yet tested.

## What we found

Early results from simulations, one calibrated model and five live runs ([full findings](docs/findings.md)):

* **Reliable and cheap.** In simulation, the bee mechanism reached one shared approach in almost every run with the fewest turns, while free discussion often deadlocked or herded. In small swarms it picks about as well as a vote; its advantage is reliability and cost.
* **Real models can judge their peers.** Qwen2.5-7B told right from wrong solutions in blind checks (AUC 0.81) and was only moderately swayed by being told what others think.
* **Large swarms need the right settings.** With 1000 agents, a quorum that grows with the swarm clearly beat a vote when options were similar (77 % vs 53 % best choice), and letting only 10 % of agents scout cut costs to a tenth to a third. Free discussion reached a decision in only 13 % of runs, and never when options were similar.
* **For answers you can count or test, use a vote or a single agent.** In our first clean comparison with real agents (GPT-4o mini, 50 maths problems), a swarm and a majority vote both got 35 right, but the swarm cost 2.7 times as much as a vote that stops at three equal answers. 48 of 50 swarms decided, but agents checking a proposal also accepted 12 of 15 wrong ones. Two earlier runs with a 7B model lost to the vote. With 50 coding problems, where agents could run programs, the swarm solved 35, the same share as a single agent at over four times the cost; a vote solved 38. Whether a swarm pays off for open-ended choices, where answers can't be counted, is not yet shown ([plan](docs/plan-open-decisions.md)).

## Setup

quorbee is pure Python (3.10+) with no dependencies.

```bash
pip install git+https://github.com/PGKM16/quorbee
```

### Quickstart

```python
from quorbee import Board, AgentTools

board = Board()
research = board.post_task("research", "Find how the payments API paginates")
board.post_task("code", "Write the sync job", depends_on=[research])
design = board.post_task("design", "Choose a retry strategy", decision=True)

tools = AgentTools(board, agent_id="agent-1")   # one per agent
board.get_decision(design)                      # winner and every option with its support
```

### Use with any model

quorbee imports no SDK. `tools.schemas(provider)` gives the tool definitions in the API's own format, and `tools.handle(response, provider)` runs every tool the model called and returns the messages that answer it, ready to append. It reads SDK response objects and raw JSON alike. An empty list means the model called no tool.

| `provider` | API | Models |
|---|---|---|
| `"openai"` | Chat Completions and every OpenAI-compatible API | GPT, DeepSeek, Mistral, Grok, Qwen, Llama, Kimi, GLM; Groq, Together, Fireworks, OpenRouter, Ollama, vLLM, SGLang, LM Studio |
| `"openai_responses"` | OpenAI Responses API | GPT and o-series |
| `"anthropic"` | Anthropic Messages API, also on Bedrock and Vertex AI | Claude |
| `"gemini"` | Gemini API and Vertex AI (`google-genai`) | Gemini, Gemma |
| `"bedrock"` | Amazon Bedrock Converse API | any tool-capable model on Bedrock |

<details><summary>OpenAI Chat Completions, and any OpenAI-compatible API</summary>

```python
from openai import OpenAI
client = OpenAI()   # or OpenAI(base_url=..., api_key=...) for DeepSeek, Mistral, Ollama, vLLM, OpenRouter, ...

messages = [{"role": "user", "content": "Take tasks from the board until none are left."}]
while True:
    response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools.schemas("openai"))
    messages.append(response.choices[0].message)
    replies = tools.handle(response, "openai")
    if not replies:
        break
    messages += replies
```
</details>

<details><summary>OpenAI Responses API</summary>

```python
items = [{"role": "user", "content": "Take tasks from the board until none are left."}]
while True:
    response = client.responses.create(model=MODEL, input=items, tools=tools.schemas("openai_responses"))
    items += response.output
    replies = tools.handle(response, "openai_responses")
    if not replies:
        break
    items += replies
```
</details>

<details><summary>Anthropic (Claude)</summary>

```python
from anthropic import Anthropic
client = Anthropic()

messages = [{"role": "user", "content": "Take tasks from the board until none are left."}]
while True:
    response = client.messages.create(model=MODEL, max_tokens=4096, messages=messages, tools=tools.schemas("anthropic"))
    messages.append({"role": "assistant", "content": response.content})
    replies = tools.handle(response, "anthropic")
    if not replies:
        break
    messages += replies
```
</details>

<details><summary>Google Gemini</summary>

```python
from google import genai
from google.genai import types
client = genai.Client()

config = types.GenerateContentConfig(tools=tools.schemas("gemini"))
contents = [types.Content(role="user", parts=[types.Part(text="Take tasks from the board until none are left.")])]
while True:
    response = client.models.generate_content(model=MODEL, contents=contents, config=config)
    contents.append(response.candidates[0].content)
    replies = tools.handle(response, "gemini")
    if not replies:
        break
    contents += replies
```
</details>

<details><summary>Amazon Bedrock (Converse)</summary>

```python
import boto3
client = boto3.client("bedrock-runtime")

messages = [{"role": "user", "content": [{"text": "Take tasks from the board until none are left."}]}]
while True:
    response = client.converse(modelId=MODEL, messages=messages, toolConfig={"tools": tools.schemas("bedrock")})
    messages.append(response["output"]["message"])
    replies = tools.handle(response, "bedrock")
    if not replies:
        break
    messages += replies
```
</details>

#### Run agents without idle calls

The loops above let the model look for work itself. That is fine for a short job, but every look at the board is a paid model call that re-reads the conversation. Agents that wait for each other spend most of their calls this way (66–72 % of all turns in our live runs). For longer runs, look for tasks in plain code and call the model only when there is one:

```python
while board.get_decision(design)["status"] == "open":     # then "done", or "undecided" if max_trips is set
    task = tools.claim_next()["task"]           # plain code, costs nothing
    if task is None:
        time.sleep(5)
        continue
    messages = [{"role": "user", "content": json.dumps(task)}]   # a new conversation per task
    schemas = tools.schemas("openai", task)     # only the tools that fit this task
    for _ in range(10):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=schemas)
        messages.append(response.choices[0].message)
        messages += tools.handle(response, "openai") or [{"role": "user", "content": "Report your result when finished."}]
        if not tools.has_task():                # reported, or the swarm has decided meanwhile
            break
    else:
        tools.release_task(task["task_id"])     # not finished after 10 calls: hand it back
```

With a scripted model, this cut model calls per decision from 39 to 8 and prompt tokens by about 90 %, for the same number of proposals and inspections. It works the same way with every provider.

Frameworks that wrap plain Python functions (LangChain, LangGraph, the OpenAI Agents SDK, Google ADK, ...) take `tools.functions()` directly. To run a single call yourself, use `tools.call(name, arguments)`; arguments may be a dict or a JSON string. If a JSON string is not valid because of raw line breaks or unescaped backslashes (common when models pass code, paths or formulas), those are accepted; a call that is cut off or malformed in any other way returns an error.

These formats are checked against the current SDKs' own types (openai, anthropic, google-genai, botocore), not yet in live runs with every model.

### Use from any MCP client

Agents that speak MCP (Claude Code, Codex, Gemini CLI, Cursor, VS Code, the OpenAI Agents SDK, ...) need no integration code. Start one server; it holds the swarm's board:

```bash
quorbee-mcp --port 8765                  # or: python -m quorbee.mcp
```

Give each agent its own address. The id in the address is how the board tells agents apart:

```bash
claude mcp add --transport http quorbee http://127.0.0.1:8765/mcp/agent-1     # Claude Code
```

| Client | Configuration |
|---|---|
| Cursor (`.cursor/mcp.json`) | `{"mcpServers": {"quorbee": {"url": "http://127.0.0.1:8765/mcp/agent-2"}}}` |
| VS Code (`.vscode/mcp.json`) | `{"servers": {"quorbee": {"type": "http", "url": "http://127.0.0.1:8765/mcp/agent-3"}}}` |
| Gemini CLI (`settings.json`) | `{"mcpServers": {"quorbee": {"httpUrl": "http://127.0.0.1:8765/mcp/agent-4"}}}` |
| Codex (`config.toml`) | `[mcp_servers.quorbee]` with `url = "http://127.0.0.1:8765/mcp/agent-5"` |
| OpenAI Agents SDK | `MCPServerStreamableHttp(params={"url": "http://127.0.0.1:8765/mcp/agent-6"})` |

Claude Desktop starts local servers only as its own subprocess, so it connects through the bridge, which ships with quorbee. In `claude_desktop_config.json`, give the full path of the Python that has quorbee installed:

```json
{"mcpServers": {"quorbee": {"command": "/path/to/python", "args": ["-m", "quorbee.mcp", "bridge", "http://127.0.0.1:8765/mcp/desktop-1"]}}}
```

The bridge works for any client that only speaks MCP over stdio. If the server needs a token, add `"--token", "..."` to the arguments or set `QUORBEE_TOKEN` in the server's `env`.

The server tells each agent how to use the tools when it connects, so a short task prompt is enough. Add `?types=code,test` to an address to limit which task types that agent takes. Swarm settings are set when the server starts (`--quorum`, `--scouts`, `--max-trips`, `--accept-quality`, `--claim-timeout`) and agents cannot change them.

The board is kept in `quorbee.db` (choose the file with `--board`, or `--memory` to keep nothing), so a server that is stopped or crashes carries on where it left off when started again. Its clock resumes too, so dances don't fade while the server is down. One server owns a board file at a time. A task held by an agent that stops answering goes back on the board after `--claim-timeout` seconds (30 minutes by default, `0` = never). If the agent finishes after all and nobody has taken the task over meanwhile, its result still counts.

The reviewer endpoint `/audit` serves the read-only history tools and needs the audit token the server prints at start-up (`Authorization: Bearer <token>`). Worker addresses never reach it. The server listens on this machine only. Before you open it to other machines (`--host 0.0.0.0`), set `--token` so only your agents can join, and put it behind HTTPS.

From Python, `MCPServer(board, port=8765).start()` (from `quorbee.mcp`) serves a board you have already filled with tasks. The server uses MCP's Streamable HTTP transport without sessions or event streams and has no dependencies. It was tested with Claude Code 2.1 (directly and through the bridge), the MCP Python SDK 2.4 (over HTTP and through the bridge) and the OpenAI Agents SDK 0.28; the other client configurations, Claude Desktop's included, follow their documentation.

If your own code hands tasks to the model instead, a minimal loop:

```python
while True:
    task = tools.claim_next()["task"]
    if task is None:
        break  # or wait: nothing is urgent enough for this agent yet
    # Hand `task` to your model. Its kind says what to do:
    #   "work"    -> do it, then complete_task
    #   "explore" -> find your own solution, then submit_candidate (with a key and a quality 0..1)
    #   "inspect" -> check the given proposal, then assess_candidate (quality 0..1)
```

Every tool returns a JSON-serialisable dict; invalid moves come back as `{"error": ...}` so the model can correct itself.

### When are two answers the same?

A swarm agrees when several agents back the same option, so the board has to recognise the same answer in different words. By default it compares the short keys the agents write. That works for exact answers such as `42` or `postgres`, but `8√6` and `8\sqrt{6}` would count as rivals. Give the board your own rule:

```python
def option_key(proposal):       # task_id, type, description, content, key, known (keys of the options so far)
    for k in proposal["known"]:
        if same_number(proposal["key"], k):
            return k            # the same option as this one
    return proposal["key"]      # a new option; raise Rejected(reason) if the proposal is unusable

board = Board(option_key=option_key)      # or Board.open(path, option_key=option_key)
```

To turn a proposal down, raise `quorbee.Rejected("test 2 fails: expected 4, got 5")`. The agent reads the reason, keeps its task and can submit an improved version. Say only what is wrong with this proposal, never what others proposed. Returning `None` does the same without a reason.

For code, run the tests and return which of them pass: solutions that behave alike become one option, whatever the agents call them. The rule is ordinary code and may be slow; other agents carry on meanwhile. Agents don't see it, and never learn that somebody else proposed the same.

### Limiting a decision

Some tasks are too hard for your agents, and without a limit they keep trying. `max_trips` caps the explorations, inspections and rejected proposals a decision may use. When they are used up, its status becomes `undecided`, tasks that depend on it stay blocked, and `board.get_decision(id)` shows the options found so far for you to decide:

```python
board.post_task("design", "Choose the storage layer", decision=True, max_trips=20)
```

There is no limit by default, because the right one grows with the swarm. For 5 agents and a quorum of 3, 20 was enough for 86 of 89 decisions in our live runs, and most needed 3 to 6.

### Large swarms

For 100 or more agents, set `scouts` and a share-based `quorum` per decision:

```python
board.post_task("design", "Choose the storage layer", decision=True, scouts=100, quorum=0.3)
```

As in a real swarm, only the scouts work on the decision. Every other agent gets no view of it and receives the outcome the usual way, as the result of a task that depends on it. These settings are for whoever sets up the swarm; agents cannot change them.

### Reviewing what happened

Every change to the board is recorded: who posted, claimed, completed, proposed, assessed or decided what, and when. Humans read it with `board.history()`; a separate reviewing agent can use `AuditorTools(board)`, which is read-only and has the same `schemas(provider)` and `handle(response, provider)`. Worker agents have no access to it, because knowing what others proposed and rated would bias their own judgement.

### Keeping a board

`Board()` lives in memory. `Board.open("swarm.db")` keeps the board in a SQLite file instead: every change is saved as it happens, and opening the file again restores the board, including open decisions and dances. Call `board.close()` when done. Only one process can hold the file at a time; agents in other processes reach the board through that process, for example the MCP server.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `quorum` | 3 | agents that must back one option at the same time; a value between 0 and 1 is a share of `scouts` |
| `scouts` | None | how many agents may take part in a decision (None = all) |
| `max_trips` | None | explorations, inspections and rejected proposals before an open decision ends as `undecided` (None = no limit) |
| `accept_quality` | 0.5 | minimum rating (0..1) to dance for an option. Models rate generously, so set this relative to your model: for Qwen2.5-7B, 0.9 separated right from wrong far better than 0.6 |
| `follow_half` | 8.0 | dance activity at which an agent is equally likely to follow or explore; higher values mean more independent exploration |
| `attrition` | 0.01 | how fast dances fade, per time unit of the board's clock |
| `claim_timeout` | None | time after which a task held by an agent that stopped answering goes back on the board (None = never) |
| `growth_rate`, `learn_rate`, `forget_rate`, ... | | task urgency and specialisation, see `quorbee/board.py` |

`quorum`, `scouts` and `max_trips` can also be set per decision in `post_task`.

### Reproducing the results

```bash
pip install -e ".[test]" && pytest            # library tests
python sim/coordination_sim.py                 # small swarms, all mechanisms
python sim/scale_sim.py 100 1000               # large swarms acting in parallel
```

The calibration experiment with a real model runs on Kaggle; see [experiments/calibration](experiments/calibration). The end-to-end test, in which a real model's agents use the tools on their own, runs there too; see [experiments/swarm](experiments/swarm).

## Works With
- **Model APIs**: OpenAI Chat Completions, OpenAI Responses API, Anthropic Claude, Google Gemini, Amazon Bedrock, and every OpenAI-compatible endpoint.
- **Agent frameworks**: LangGraph, OpenAI Agents SDK, Google ADK, LangChain (via plain Python functions).
- **MCP clients**: Claude Code, Cursor, VS Code, Codex, Gemini CLI, OpenAI Agents SDK, and Claude Desktop through the included bridge.
- **Languages**: Pure Python 3.10+, zero dependencies.

## Use Cases
With evidence so far (see [findings](docs/findings.md)):
- Agents of similar skill converging on one shared answer, without leaders or endless discussion (simulation, and one calibrated model on math problems).
- Large swarms (100–1000 agents) that need to converge on a decision (simulation).
- Auditing what a swarm did without exposing workers to each other’s reasoning (built into the design).

Built for, but not yet tested:
- Coordinating multiple coding agents on a shared codebase without message storms.
- Reducing token spend in multi-agent research or analysis pipelines.
- Adding decentralized decision-making to LangGraph or OpenAI Agents SDK workflows.

## FAQ
**Is Quorbee a replacement for LangGraph or CrewAI?**  
No. Quorbee is a coordination layer, not a full agent framework. It can be used inside LangGraph, the OpenAI Agents SDK, or alongside CrewAI/AutoGen.

**Does Quorbee require a central orchestrator?**  
No. Decisions emerge through quorum sensing on a shared board. There is no central controller.

**Which models has it been tested with?**  
It has been calibrated on Qwen2.5-7B-Instruct. The tool formats are checked against the OpenAI, Anthropic, Gemini and Bedrock SDKs' own types, but have not yet been run live with those models.

**Can agents change swarm settings?**  
No. Quorum, scout count, and quality thresholds are set by the human operator.

## References

1. Kim, L. & Kim, S. (2026). *The Coach of a Collective Mind. Growth, Mutual Adaptation, and Verifiability in Collectives of Heterogeneous AI Agents.* Zenodo (preprint). https://zenodo.org/records/23984916
2. METR & Redwood Research (2026, August 26). *Brief independent investigation of agents' behavior, reasoning and collaboration in the OpenAI / Hugging Face hacking incident.* https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/
3. Seeley, T. D., Visscher, P. K., Schlegel, T., Hogan, P. M., Franks, N. R., & Marshall, J. A. R. (2012). *Stop Signals Provide Cross Inhibition in Collective Decision-Making by Honeybee Swarms.* Science, 335(6064), 108–111. https://doi.org/10.1126/science.1210361
4. Niven, J. E. (2012). *How Honeybees Break a Decision-Making Deadlock.* Science, 335(6064), 43–44. https://www.sciencemagazinedigital.org/sciencemagazine/20120106?folio=43
5. Li, T., et al. (2026). *The audience shapes the information content of the honey bee waggle dance.* PNAS, 123(…). https://doi.org/10.1073/pnas.2518687123
