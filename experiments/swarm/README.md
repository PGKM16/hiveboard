# End-to-end: a swarm of real model agents uses quorbee on its own

The calibration experiment measured how well a model judges; the simulations showed which rules work. Here the model works on its own: agents get quorbee's tools and decide themselves what to answer and how to rate it (next step 2 in [AGENTS.md](../../AGENTS.md)).

## What it does

1. Each problem is a decision task on its own board, worked by a swarm of 5 agents. Agents start two rounds apart, as real agents rarely start at the same moment.
2. The harness looks for tasks in plain code and calls the model only when an agent has one, each task in a new conversation (the README's "Run agents without idle calls"). Tool calls run through `AgentTools.handle(response, "openai")`, as in any user's agent loop. The model writes its own answers, keys and quality ratings.
3. An agent that answers without calling a tool is reminded to report; after 4 calls its task is handed back. The board's clock counts rounds, so results don't depend on the model's speed.
4. Baseline: a majority vote over 5 independent solutions per problem (answers grouped by mathematical equivalence, as the boards do through `option_key`), the same vote stopping at 3 equal answers, and a single agent. A solution without a final answer is asked for again, as in the swarm.
5. Reports how often swarms decide, how often they are right, their cost in dollars, calls and tokens, tool-call errors, whether self-reported quality separates right from wrong (AUC), and how often equivalent answers were filed under different keys.

Problems should suit the model: if it solves nearly all or nearly none, a swarm and a vote cannot differ. The default is GPT-4o mini on 50 MATH problems of levels 4–5, the same ones as in the Qwen2.5-7B runs. For strong models there are the 63 final-answer problems of HMMT February 2026 and AIME 2026 (MathArena). Models may have seen any of these in training; that affects the swarm and the vote alike.

## Running it

`swarm.ipynb` is self-contained (it embeds the library, the grading code and `swarm.py`). It runs on Kaggle, Colab or any machine with Jupyter; no GPU is needed.

* On Kaggle: **Internet on**, and your OpenRouter key under *Add-ons → Secrets* as `OPENROUTER_API_KEY`. Elsewhere, set it as an environment variable.
* `API_MODEL`: any OpenRouter model with tool support. The notebook checks this and prints the price.
* `MAX_COST` stops new calls once that much is spent; calls already running still finish.
* The vote runs first and shows whether the problems are hard enough for the model.
* `votes.json`, `swarm.json` (saved after every round) and `summary.json` hold the results.

`BASE_URL = None` runs a local model on Kaggle's GPUs (T4 x2) instead.

Without a GPU, `python swarm.py --dry-run` (with `experiments/calibration` and the repository root on `PYTHONPATH`) runs the whole pipeline with the stand-in model. It checks the harness only; its numbers say nothing about any model.

After changing the library or `swarm.py`, rebuild the notebook:

```bash
pip install nbformat
python experiments/swarm/build_notebook.py
```

## Results so far

| Run | Instructions | Swarm correct | Proposals correct | Vote of 5 | Single agent |
|---|---|---|---|---|---|
| 1 (Qwen2.5-7B, 50 problems) | "work out your solution, then call submit_candidate" | 36 % | 25 % | 70 % | 62 % |
| 2 (rerun, same problems and settings) | full working first, then the tool call | 30 % | 49 % of the few that arrived; 44 % of all first answers | 74 % | 70 % |

Run 3, a trial with DeepSeek V4.1 Flash on 10 contest problems: swarm 9 of 10, vote 10 of 10, too easy to compare quality ([docs/findings.md](../../docs/findings.md), section 6).

Run 4, GPT-4o mini on the 50 MATH problems: swarm and vote 35 of 50 each, the swarm at a higher cost (section 7). Runs 1 and 2 are analysed in section 5. A decision now ends after 20 trips (`Settings.max_trips`), which these runs did not have. In run 2, 87 % of first answers never reached the board, because of broken JSON and a harness limit of 256 tokens on retries. Both are fixed, but not yet measured in a new run.

## Settings

The swarm settings follow the simulation: quorum 3, `follow_half` 8. `accept_quality` is quorbee's default of 0.5 for API models, not calibrated for any of them; 0.9 was used for Qwen2.5-7B, which rates generously. Dances fade by 0.05 per round.

## Files

| File | Purpose |
|---|---|
| `swarm.ipynb` | the notebook to run |
| `swarm.py` | agents, model back ends, swarm loop, baseline and analysis |
| `build_notebook.py` | rebuilds the notebook from the sources |
