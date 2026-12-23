# Working on quorbee

Guidance for anyone working on this repository, human or AI coding agent. It records the design decisions that are not obvious from the code, the evidence behind them, and what comes next. Read it before changing the library.

## What quorbee is

A coordination layer for LLM agent swarms, modelled on how honeybees reach collective decisions. Agents never message each other; they only read and write a shared board. Two mechanisms run on it:

* **Decisions** follow honeybee nest-site selection: options are sites, agents explore or follow dances, inspect sites themselves, dance with a strength that fades over time, and a site wins at a quorum of simultaneous supporters (`quorbee/nest.py`).
* **Work** is shared out by response thresholds, as in ant and bee colonies (`quorbee/board.py`).

The promise: agents of similar skill reach **one shared approach** reliably and cheaply, without leaders, herding or endless discussion. Picking the best option is welcome but secondary. See `docs/findings.md` for the evidence.

## Ground rules

1. **Stay close to the bees, and test before adding.** New mechanisms are modelled on how real swarms work. A change goes in only if a simulation or measurement shows it helps; otherwise leave it out, with a short note on why. Complexity added "just in case" is a bug.
2. **Workers never learn what other agents think.** Worker agents (`AgentTools`) get no history, no support counts, no ratings by others and no hint of how close an option is to the quorum. In our calibration, telling a model what others think moved its judgement; in a real swarm, a bee inspecting a site doesn't know how many others like it either. Giving workers a readable history was tried once and reverted because it weakened the system.
3. **The history is for humans and reviewers only.** `board.history()` and the read-only `AuditorTools` exist for people and a separate reviewing agent. Worker tool descriptions and the MCP server's worker instructions do not mention logging or the history, and the MCP server's `/audit` endpoint needs a token that workers are never given.
4. **Swarm settings belong to whoever sets up the swarm.** `quorum`, `scouts` and the other `Config` values are never exposed to worker agents, just as bees don't choose their quorum.
5. **Honest claims.** The goal is a well-made tool with a clearly stated, evidence-backed promise, not a scientific paper. Don't claim more than the findings show; say what was measured, on which model.
6. **Model- and framework-agnostic.** The core library has no dependencies and imports no framework or vendor SDK. Each model API's wire format lives in `providers.py` as plain dicts, read by key or attribute so SDK objects and raw JSON both work; a new API format goes there with a round-trip test in `tests/test_providers.py`. Everything else goes on top of `AgentTools`.

## Decisions so far, and why

| Decision | Evidence |
|---|---|
| Quorum instead of consensus | Consensus was slower and far less reliable in every simulated setting |
| Dance decay kept | Without it, swarms facing many similar options stalled in 38–52 % of runs |
| Stop signals (cross-inhibition) removed | Implemented and tested; added nothing on top of decay |
| Identical outcomes are one site | Treating them as rivals threw away the strongest signal, independent agreement |
| A poor rating means "no dance", never a veto | Matches the bees; vetoes let one harsh or noisy agent block good options |
| `scouts` and quorum as a share of scouts | With 1000 agents, a fixed quorum of 3 wasted the swarm's size; a growing quorum beat a vote on similar options (77 % vs 53 %), and scouts cut cost to a tenth to a third |
| `follow_half` default 8 | Best in small swarms with the measured values |
| Badly escaped JSON arguments accepted, nothing else repaired | Raw line breaks and stray backslashes in long answers cost a live run most of its proposals; replayed, 192 of 204 lost first answers are read. Valid JSON is never touched, cut-off calls stay errors |
| Agents look for tasks in plain code, not through the model (`has_task`, README recipe) | Idle turns were 66–72 % of all turns in the live runs. In the scripted swarm (1000 problems), 39 → 8 model calls and about 90 % fewer prompt tokens per decision, for the same number of useful actions. The simulations always assumed resting agents cost nothing |
| `option_key` on the board, not a smarter default | The same answer under three spellings cost a swarm with a strong model twice the calls. What counts as the same depends on the task (equal numbers, same tests pass), so whoever sets up the swarm supplies it. The agent is told its own spelling back, so it doesn't learn that others found the option |
| `assess_candidate` takes no key | An agent holds one inspection at a time, so the key was redundant; retyping it caused every tool error in the strong-model run |
| Scores read from digit probabilities | Calibration must not depend on a model following an output format |
| Rejections carry a reason and the agent keeps its task | Without one, agents repeated the same mistake; 8 hopeless coding problems took 64 % of the swarm's money. The reason is about the agent's own proposal only (rule 2) |
| `max_trips`, off by default | 20 trips would have halved the cost of the coding run and lost 3 of 89 decisions over two runs; the right number depends on the size of the swarm |
| No shorter instructions | Measured on single agents: no fewer tokens |

Measured for Qwen2.5-7B-Instruct on MATH (levels 4–5): judgement noise σ ≈ 0.11 (blind-check AUC 0.81) and sycophancy s ≈ 0.2. Models rate generously, so `accept_quality` must be set relative to the model (0.9 worked for this one; 0.6 accepted two thirds of wrong solutions).

## Repository layout

| Path | Contents |
|---|---|
| `quorbee/board.py` | the board: tasks, response thresholds, decisions, history |
| `quorbee/nest.py` | nest-site selection: sites, dances, decay, scouts, quorum |
| `quorbee/tools.py` | `AgentTools` for workers, `AuditorTools` for reviewers, JSON schemas |
| `quorbee/providers.py` | tool schemas and tool-call handling per model API (OpenAI incl. compatible APIs, OpenAI Responses, Anthropic, Gemini, Bedrock); no SDK imports |
| `quorbee/store.py` | SQLite file behind `Board.open(path)`: every change saved as it happens, one process per file |
| `quorbee/mcp.py` | MCP server (Streamable HTTP, stdlib only): one board for a swarm, `/mcp/<agent_id>` for workers, token-protected `/audit` for reviewers; `bridge` for stdio-only clients such as Claude Desktop |
| `tests/` | unit tests, run in CI on Python 3.10–3.13 |
| `sim/coordination_sim.py` | small swarms, all mechanisms compared |
| `sim/scale_sim.py` | 100 and 1000 agents acting in parallel; uses the library's own `scouts` and `quorum` |
| `experiments/calibration/` | Kaggle notebook measuring judgement and sycophancy of a real model |
| `experiments/swarm/` | notebook: swarms of real model agents using the tools on their own, against a majority vote; through an API or on Kaggle GPUs |
| `experiments/coding/` | notebook: swarms that write and run programs, against independent agents and a vote by behaviour |
| `experiments/design/` | notebook: step 1 of the plan, whether agents can tell good designs from bad ones; designs are scored by simulators |
| `docs/plan-open-decisions.md` | the next experiment: open-ended decisions, with criteria for success and failure |
| `docs/findings.md` | results summary; update it when new evidence changes a decision |

The simulations run the library's own decision code, so their results describe what the library does. Keep it that way: don't reimplement mechanisms inside `sim/`.

## Workflow

```bash
pip install -e ".[test]"
pytest -q                               # must pass before every merge
python sim/coordination_sim.py          # quick check that the simulations still run
python sim/scale_sim.py 100             # large-swarm check (about a minute)
```

* Work on a branch and merge into `main` through a pull request once CI passes. Don't force-push `main`.
* After changing the library or an experiment's `*.py`, rebuild its notebook: `python experiments/calibration/build_notebook.py`, `python experiments/swarm/build_notebook.py`, `python experiments/coding/build_notebook.py` and `python experiments/design/build_notebook.py` (need `nbformat`). `python experiments/swarm/swarm.py --dry-run` (with `experiments/calibration` and the repository root on `PYTHONPATH`) checks the swarm harness without a GPU.
* If a change affects results, rerun the relevant simulation and update `docs/findings.md` and the README so every published number matches the code.

## Next steps

Ordered by importance for real use with current frontier models:

1. **Pluggable quality.** `option_key` decides when two proposals are the same option (e.g. "which tests pass" for code). Still missing: an assessor for quality (tests, linters, a build; an LLM rating as fallback).
2. **End-to-end demo with real agents.** So far all experiments drove the agents through a harness. In `experiments/swarm/`, Qwen2.5-7B used the tools on its own on MATH and lost to a majority vote twice (`docs/findings.md`, section 5). Don't tune the library further to this model. A strong model (DeepSeek V4.1 Flash) used the tools well but solved every contest problem it finished (section 6). GPT-4o mini tied with the vote at a higher cost (section 7), so more maths runs won't help. In coding, with programs agents could run, it did no better than a single agent (section 8). Next: decisions whose answers cannot be counted, following `docs/plan-open-decisions.md` (step 1 is built in `experiments/design/`, not yet run); its criteria for success and failure are fixed before the run. Only if that succeeds: frontier-model agents through the MCP server, e.g. several Claude Code or Codex agents, each on its own `/mcp/<agent_id>`. Show a swarm of frontier-model agents solving a small real task (e.g. code with tests) through the tools, compared with free discussion or an orchestrator.
3. **Test response thresholds.** Task allocation is implemented but untested. In large swarms it is also the natural way to decide who scouts.
4. **Calibrate more models and task types** with `experiments/calibration/`.

Open housekeeping: reference 5 in the README (Li et al., PNAS 2026) has an incomplete volume entry.
