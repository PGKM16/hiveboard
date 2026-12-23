# Design: can agents tell good designs from bad ones?

For answers that can be counted or tested, a swarm did no better than a vote or a single agent ([findings](../../docs/findings.md), sections 5 to 8). This is step 1 of [the plan](../../docs/plan-open-decisions.md) for open-ended decisions. **No swarm takes part.** It checks, for little money, whether one could help at all:

1. Do independent proposals differ enough in quality?
2. Can agents tell good ones from bad ones without testing them?

## How it works

* **24 situations** (`tasks.py`), such as a cache, a lift or a shop's orders. Agents write a policy as a small Python function and explain it. They are told it cannot be tested beforehand.
* **A simulator they do not know of** (`worlds.py`) scores every design on 16 hidden workloads. 0 is a simple standard policy, 1 a good one written by hand (`references.py`). In every situation the two are clearly apart, and stay so on other workloads.
* **10 independent designs** per situation. One that crashes on a tiny sample goes back to its author with the error, at most twice.
* **3 fresh agents rate each design,** seeing only that one, as an inspecting agent on the board does.
* For information, one agent also reads five designs at once and picks. That is the main rival in step 2.

The result ends with GO, STOP or INCOMPLETE. The limits were fixed in the plan before the first run.

## Running it

`design.ipynb` is self-contained. On Kaggle: Internet on, no GPU, your OpenRouter key as the secret `OPENROUTER_API_KEY`. `MODELS` sets the models and the most to spend on each. The notebook runs programs written by models: use a throwaway machine such as Kaggle, not your own computer (see `../coding/README.md`).

`python design.py --dry-run` (with `experiments/coding`, `experiments/swarm`, `experiments/calibration` and the repository root on `PYTHONPATH`) checks the pipeline with scripted models: judges that recognise good designs must give GO, judges that guess STOP.

After changing the library or an experiment's `*.py`, rebuild the notebook with `python experiments/design/build_notebook.py`.
