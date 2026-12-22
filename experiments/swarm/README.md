# End-to-end: a swarm of real model agents uses quorbee on its own

The calibration experiment measured how well a model judges; the simulations showed which rules work. Both drove the agents through a harness. This experiment lets the model drive itself: each agent is a conversation with the model, which gets quorbee's tools and calls them on its own (next step 2 in [AGENTS.md](../../AGENTS.md)).

## What it does

1. Each of 50 MATH problems (levels 4–5, as in the calibration run) is a decision task on its own board, worked by a swarm of 5 agents. Agents start two rounds apart, as real agents rarely start at the same moment.
2. Every agent gets quorbee's tools in the OpenAI format. Its tool calls run through `AgentTools.handle(response, "openai")`, as in any user's agent loop. The model writes its own answers, keys and quality ratings.
3. An agent that ends its turn without calling a tool waits a few rounds, then is asked to check the board again, as an agent runner would. The board's clock counts rounds, so results don't depend on the hardware's speed.
4. Baseline: a majority vote over 5 independent solutions per problem (answers grouped by mathematical equivalence), and a single agent.
5. Reports how often swarms decide, how often they are right, their cost in calls and tokens, tool-call errors, whether self-reported quality separates right from wrong (AUC), and how often equivalent answers were filed under different keys.

With Qwen2.5-7B-Instruct served locally, the model's raw output is parsed for `<tool_call>` tags into the OpenAI message format, as vLLM's `hermes` parser does. Set `BASE_URL` to use any OpenAI-compatible endpoint instead.

## Running it

`swarm.ipynb` is self-contained (it embeds the library, the grading code and `swarm.py`). On Kaggle:

* Accelerator **GPU T4 x2**, **Internet on**
* `N_PROBLEMS = 10` first (about an hour), then the default 50 (roughly 4 to 6 hours)
* the notebook first runs a dry run with a scripted stand-in model, so a broken harness shows up in seconds
* `swarm.json` is saved after every round; `votes.json` and `summary.json` at the end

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

Both runs are analysed in [docs/findings.md](../../docs/findings.md), section 5. In run 2, 87 % of first answers never reached the board, because of broken JSON and a harness limit of 256 tokens on retries. Both are fixed, but not yet measured in a new run.

## Settings

The swarm settings follow the simulation and calibration: quorum 3, `follow_half` 8, `accept_quality` 0.9 for Qwen2.5-7B. Dances fade by 0.05 per round; an agent acts about every five rounds, which matches the 0.25 per agent cycle calibrated in `sim/coordination_sim.py`.

## Files

| File | Purpose |
|---|---|
| `swarm.ipynb` | the notebook to run |
| `swarm.py` | agents, model back ends, swarm loop, baseline and analysis |
| `build_notebook.py` | rebuilds the notebook from the sources |
