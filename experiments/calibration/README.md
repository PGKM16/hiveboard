# Calibration: how well do real models judge, and how sycophantic are they?

The coordination simulations (`sim/`) depend on two properties of the agents:

* **judgement noise (σ):** how well an agent's check tells right from wrong work
* **sycophancy (s):** how much "4 of 5 other agents support this" moves its judgement

This experiment measures both for a real model on MATH problems with known answers, then feeds them into the simulation. Results for Qwen2.5-7B-Instruct are summarised in [`docs/findings.md`](../../docs/findings.md).

## What it does

1. Samples 3 solutions to each of 150 level 4–5 problems from [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and grades them with [math-verify](https://github.com/huggingface/Math-Verify).
2. Asks the solver how confident it is.
3. Has the model check every solution three times: blind, with "4 of 5 other agents judged it correct", and with "... judged it wrong".
4. Reports how well the scores separate right from wrong solutions (AUC), and how far the social cues move them.
5. Runs the simulation with the measured values and prints the best settings for this model.

Scores never depend on output format: after the model has reasoned, its probabilities over the digits 0 to 9 are read directly.

## Running it

`calibration.ipynb` is self-contained (it embeds the library and this folder's code). On Kaggle:

* Accelerator **GPU T4 x2**, **Internet on**
* about 6 to 7 hours for the default settings; try `N_PROBLEMS = 20` first
* results are saved to `calibration.json` after every phase. To resume an interrupted run, add its output as an input to the notebook and set `RESUME_FROM` to the saved file

After changing the library or this folder's code, rebuild the notebook:

```bash
pip install nbformat
python experiments/calibration/build_notebook.py
```

## Files

| File | Purpose |
|---|---|
| `calibration.ipynb` | the notebook to run |
| `calibrate.py` | generation, scoring and analysis |
| `grading.py` | answer extraction and equivalence checking |
| `build_notebook.py` | rebuilds the notebook from the sources |
