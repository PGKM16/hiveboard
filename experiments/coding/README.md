# Coding: can a swarm use the fact that programs can be run?

In maths, a swarm only tied with a majority vote, because checking an answer is about as hard as finding it ([findings](../../docs/findings.md), section 7). A program can be checked by running it. This experiment tests whether that is enough for a swarm to earn its cost.

## What it does

1. **Problems:** 50 easy and medium problems from LiveCodeBench's newest file (2025) whose programs read stdin. They appeared after GPT-4o mini's training data ends. Hidden tests grade the outcome; no agent and no rule sees them.
2. **Agents** have quorbee's tools and `run_code`, which runs a program on the problem's examples or on any input. An agent checking a proposal can run it too.
3. **When two programs are the same option** (`option_key`): they print the same on the examples and on about 8 further inputs, written once per problem by the model, without expected outputs. A program that fails an example is no option.
4. **Compared with independent agents,** which have the same tools and instructions but work alone: a single agent, the first program that passes the examples, a vote by behaviour, and that vote stopping at 3 alike.
5. **Two wordings** of quorbee's instructions are compared with single agents: the current one, which makes agents write out their working twice, and a shorter one. The library changes only if the shorter one is cheaper and not worse. The swarm and the independent agents above both use the shorter one.

The rule to beat is the first program that passes the examples: it costs a fifth of a vote.

## Running it

`coding.ipynb` is self-contained. On Kaggle: Internet on, no GPU, your OpenRouter key as the secret `OPENROUTER_API_KEY`. `MAX_COST` (default $4) stops new calls once that much is spent.

**The notebook runs programs written by a model.** `sandbox.py` limits their time, memory and file size, hides environment variables from them and, as root, runs them as an unprivileged user, without network where the machine allows it. That guards against accidents, not against an attacker. Run it on a throwaway machine such as Kaggle, not on your own computer.

`python coding.py --dry-run` (with `experiments/swarm`, `experiments/calibration` and the repository root on `PYTHONPATH`) checks the pipeline with a scripted model. It runs only small fixed programs.

After changing the library, `swarm.py` or `coding.py`, rebuild the notebook with `python experiments/coding/build_notebook.py`.
