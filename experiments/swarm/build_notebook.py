"""Assemble the self-contained Kaggle notebook for the end-to-end swarm test.

    pip install nbformat && python experiments/swarm/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
HB = HERE.parents[1]  # repository root

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# End-to-end: a swarm of real model agents uses quorbee on its own

So far every quorbee experiment drove the agents through a harness. Here the model itself decides what to do: each agent is a conversation with **Qwen2.5-7B-Instruct**, which gets quorbee's tools in the OpenAI format and calls them on its own. Its calls run through `AgentTools.handle(response, "openai")`, exactly as in any user's agent loop. Nothing is forced: the model writes its own answers, keys and quality ratings.

* Each MATH problem (levels 4–5) is a **decision task** on its own board, worked by a swarm of 5 agents that start a little apart.
* An agent that ends its turn without a tool call waits a few rounds and is asked to check the board again, as an agent runner would.
* Baseline: a **majority vote** over 5 independent solutions to the same problems, plus a single agent.

What it measures: how often swarms reach a decision, how often it is right, what it costs (model calls, tokens), how often tool calls go wrong, whether the model's self-reported quality separates right from wrong, and how often equivalent answers end up under different keys.

**Kaggle settings:** Accelerator *GPU T4 x2*, *Internet on*. Try `N_PROBLEMS = 10` first (about an hour); the default 50 takes roughly 4 to 6 hours. Results are saved to `swarm.json` after every round.
""")

code("""
MODEL = "Qwen/Qwen2.5-7B-Instruct"     # split over both T4s
LEVELS = (4, 5)                         # as in the calibration run
N_PROBLEMS = 50                         # one swarm each; try 10 first
SEED = 0
AGENTS = 5                              # per swarm; the vote baseline uses as many solutions
QUORUM = 3
ACCEPT_QUALITY = 0.9                    # Qwen2.5-7B rates generously (see docs/findings.md)
TEMPERATURE = 0.7
LONG_TOKENS, SHORT_TOKENS = 1536, 256   # solving or checking / any other turn
BATCH_SIZE, SHORT_BATCH_SIZE = 8, 32    # most conversations per batch (solving / other turns)
MAX_BATCH_TOKENS = 12000                # most padded prompt tokens per batch; lower it if the GPUs run out of memory
PREFILL_CHUNK = 1024                    # prompts are read in pieces of this many tokens, so long conversations fit
# Optional: use an OpenAI-compatible endpoint (vLLM, OpenRouter, an API) instead of the local model.
# Put its key in Kaggle's secrets as OPENAI_API_KEY. None = local model.
BASE_URL = None                         # e.g. "https://openrouter.ai/api/v1"
API_MODEL = None                        # e.g. "qwen/qwen-2.5-7b-instruct"
""")
code("!pip install -q math-verify")

md("## Code (embedded, so nothing needs uploading)")
code("import os\nos.makedirs('quorbee', exist_ok=True)")
for name in ["__init__.py", "board.py", "nest.py", "providers.py", "store.py", "tools.py", "mcp.py"]:
    code(f"%%writefile quorbee/{name}\n" + (HB / "quorbee" / name).read_text())
code("%%writefile grading.py\n" + (HB / "experiments" / "calibration" / "grading.py").read_text())
code("%%writefile swarm.py\n" + (HERE / "swarm.py").read_text())

md("## Check the harness first (a scripted stand-in model, a few seconds on the CPU)")
code("""
from swarm import dry_run
print(dry_run())
""")

md("## Data")
code("""
import random
from datasets import load_dataset

math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
pool = [r for r in math500 if r["level"] in LEVELS]
rows = random.Random(SEED).sample(pool, min(N_PROBLEMS, len(pool)))
problems = [r["problem"] for r in rows]
golds = [r["answer"] for r in rows]
print(len(pool), "problems at levels", LEVELS, "->", len(problems), "used")
""")

md("## Model")
code("""
from swarm import OpenAIChat, TransformersChat

if BASE_URL:
    from kaggle_secrets import UserSecretsClient
    from openai import OpenAI

    client = OpenAI(base_url=BASE_URL, api_key=UserSecretsClient().get_secret("OPENAI_API_KEY"))
    chat = OpenAIChat(client, API_MODEL, max_tokens=LONG_TOKENS, temperature=TEMPERATURE)
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
    chat = TransformersChat(model, tok, LONG_TOKENS, SHORT_TOKENS, TEMPERATURE, BATCH_SIZE, SHORT_BATCH_SIZE, MAX_BATCH_TOKENS,
                            PREFILL_CHUNK)
""")

md("""
## Smoke test: one agent, one problem

Shows the agent's conversation turn by turn. Look for proper tool calls (`claim_next`, then `submit_candidate` with a key and a quality) rather than plain text.
""")
code("""
import json
from swarm import Settings, run_swarms

smoke = run_swarms(problems[:1], chat, Settings(agents=1, quorum=1, max_rounds=6), seed=SEED, log=lambda *_: None)[0]
for m in smoke["agents"][0]["messages"][1:]:
    text = m.get("content") or ""
    calls = [f"{c['function']['name']}({c['function']['arguments'][:200]})" for c in m.get("tool_calls", [])]
    print(f"--- {m['role']}:", (text[-500:] if m["role"] == "assistant" else text[:300]), *calls, sep="\\n")
print("\\ndecision:", smoke["decision"]["status"], smoke["decision"]["winner"], "| gold:", golds[0])
""")

md("## Run the swarms")
code("""
import time
from swarm import Settings, run_swarms

settings = Settings(agents=AGENTS, quorum=QUORUM, accept_quality=ACCEPT_QUALITY)
t0 = time.time()


def checkpoint(records):
    with open("swarm.json", "w") as f:
        json.dump({"model": API_MODEL if BASE_URL else MODEL, "settings": vars(settings), "levels": LEVELS,
                   "seed": SEED, "golds": golds, "swarms": records}, f)


records = run_swarms(problems, chat, settings, seed=SEED, checkpoint=checkpoint)
checkpoint(records)
print(f"swarms done in {(time.time() - t0) / 60:.1f} min")
""")

md("## Baseline: majority vote over independent solutions")
code("""
from swarm import run_vote

t0 = time.time()
votes = run_vote(problems, chat, AGENTS)
with open("votes.json", "w") as f:
    json.dump({"golds": golds, "votes": votes}, f)
print(f"votes done in {(time.time() - t0) / 60:.1f} min")
""")

md("## Results")
code("""
from swarm import analyze

text, summary = analyze(records, votes, golds, settings)
print(text)
with open("summary.json", "w") as f:
    json.dump({"model": API_MODEL if BASE_URL else MODEL, "settings": vars(settings), **summary}, f, indent=1)
""")

md("""
**How to read it**

* **swarm, undecided -> leading option** is the fair comparison with the vote: every problem gets an answer, the decision where there is one, otherwise the option with the most support. **decided only** shows how good quorum decisions are when they happen.
* **model calls** counts every turn, including short ones (claiming, waiting); **generated tokens** is the better measure of cost. Every turn also re-reads the conversation (**prompt tokens**).
* **tool calls with an error** shows whether the model can use the tools unaided; the most common errors are listed.
* **self-reported quality AUC** near 0.5 means the ratings the model writes into its tool calls do not tell right from wrong. Then `accept_quality` cannot filter wrong options and the swarm relies on independent agreement alone.
* **equivalent answers under different keys** splits support for one answer over several options. Pluggable keys (next step 1 in AGENTS.md) are meant to fix this.
* `swarm.json` holds every conversation and board history, `votes.json` the baseline, and `summary.json` the numbers.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, HERE / "swarm.ipynb")
print("cells:", len(cells))
