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
# quorbee end-to-end: a swarm of real model agents against a majority vote

Each problem is a **decision task** on its own board, worked by a swarm of 5 agents. The agents use quorbee's tools on their own: the model writes its own answers, keys and quality ratings, and its calls run through `AgentTools.handle(response, "openai")`, as in any user's agent loop. The harness looks for tasks in plain code and calls the model only when an agent has one.

The baseline is a **majority vote** over 5 independent solutions to the same problems, plus a single agent. For cost, the fair comparison is the vote that stops as soon as 3 answers agree.

**Setup:** *Internet on*, **no GPU needed**. Add your OpenRouter key under *Add-ons → Secrets* as `OPENROUTER_API_KEY` and attach it to this notebook. `MAX_COST` stops the run before it spends more.

The vote runs first, because it shows whether the problems are hard enough: if a single agent already solves nearly all of them, a swarm cannot show any benefit.
""")

code("""
# Pick problems the model gets right about half the time: only then can a swarm and a vote differ.
API_MODEL = "openai/gpt-4o-mini"        # any OpenRouter model with tool support; checked below
DATASETS = ["HuggingFaceH4/MATH-500"]   # levels 4-5 only, the same 50 problems as our Qwen2.5-7B runs
N_PROBLEMS = 50                         # None = all
MAX_COST = 2.0                          # dollars for the whole notebook
MAX_TOKENS = 8000                       # most tokens per model call, reasoning included
# For a strong reasoning model: API_MODEL = "deepseek/deepseek-v4.1-flash", MAX_TOKENS = 64000 and
# DATASETS = ["MathArena/hmmt_feb_2026", "MathArena/aime_2026"] (63 problems; too easy for this model).
TEMPERATURE = None                      # None = the model's default
SEED = 0
AGENTS = 5                              # per swarm; the vote baseline uses as many solutions
QUORUM = 3
ACCEPT_QUALITY = 0.5                    # quorbee's default; not calibrated for this model

BASE_URL = "https://openrouter.ai/api/v1"   # or any other OpenAI-compatible endpoint
KEY_NAME = "OPENROUTER_API_KEY"         # name of the Kaggle secret (or environment variable)

# To run a local model on Kaggle's GPUs (T4 x2) instead, set BASE_URL = None. MAX_TOKENS = 1536 and
# ACCEPT_QUALITY = 0.9 fit this one.
MODEL = "Qwen/Qwen2.5-7B-Instruct"
BATCH_SIZE = 8                          # most conversations per batch
MAX_BATCH_TOKENS = 12000                # most padded prompt tokens per batch
PREFILL_CHUNK = 1024                    # prompts are read in pieces of this many tokens
""")
code("!pip install -q math-verify openai")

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

md("## Model")
code("""
from swarm import OpenAIChat, TransformersChat

if BASE_URL:
    from openai import OpenAI

    try:
        from kaggle_secrets import UserSecretsClient

        key = UserSecretsClient().get_secret(KEY_NAME)
    except ImportError:  # not on Kaggle
        key = os.environ[KEY_NAME]
    client = OpenAI(base_url=BASE_URL, api_key=key, timeout=1200, max_retries=0)  # OpenAIChat retries itself
    prices = (0.0, 0.0)
    if "openrouter.ai" in BASE_URL:
        import json, urllib.request

        listed = {m["id"]: m for m in json.load(urllib.request.urlopen(BASE_URL + "/models"))["data"]}
        usable = {i: m for i, m in listed.items() if "tools" in (m.get("supported_parameters") or [])}
        price = lambda m: tuple(float(m["pricing"][k]) for k in ("prompt", "completion"))
        if API_MODEL not in usable:
            maker = API_MODEL.split("/")[0]
            for i, m in sorted(usable.items()):
                if i.startswith(maker + "/"):
                    print(f"{i:55} ${price(m)[0] * 1e6:.3f} in, ${price(m)[1] * 1e6:.3f} out per million tokens")
            raise SystemExit(f"{API_MODEL} is not on OpenRouter or has no tool support; pick one from the list above")
        prices = price(usable[API_MODEL])
        print(f"{API_MODEL}: ${prices[0] * 1e6:.3f} in, ${prices[1] * 1e6:.3f} out per million tokens")
    chat = OpenAIChat(client, API_MODEL, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, budget=MAX_COST, prices=prices)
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
    chat = TransformersChat(model, tok, MAX_TOKENS, TEMPERATURE or 0.7, BATCH_SIZE, MAX_BATCH_TOKENS, PREFILL_CHUNK)
NAME = API_MODEL if BASE_URL else MODEL


def bill():
    if BASE_URL:
        print(f"so far: ${chat.spent:.2f} of ${MAX_COST:.2f}, {chat.calls} calls, {chat.cut_off} cut off at MAX_TOKENS, {chat.empty} without an answer, {chat.failed} failed")
        if chat.failed:
            print("last error:", chat.last_error)
""")

md("## Data")
code("""
import random
from datasets import load_dataset

pool = [
    r
    for name in DATASETS
    for r in load_dataset(name, split="test" if "MATH-500" in name else "train")
    if r.get("level", 5) in (4, 5)  # MATH only; the other sets have no levels
]
rows = random.Random(SEED).sample(pool, min(N_PROBLEMS or len(pool), len(pool)))
problems = [r["problem"] for r in rows]
golds = [str(r["answer"]) for r in rows]
print(len(pool), "problems in", DATASETS, "->", len(problems), "used")
""")

md("""
## Smoke test: one agent, one problem

Shows the agent's conversation turn by turn. The first message is the task from the board. Look for a proper `submit_candidate` call with a key and a quality rather than plain text.
""")
code("""
import json
from swarm import Settings, run_swarms

smoke = run_swarms(problems[:1], chat, Settings(agents=1, quorum=1, max_rounds=6), seed=SEED, log=lambda *_: None)[0]
for m in (m for c in smoke["agents"][0]["conversations"] for m in c[1:]):
    text = m.get("content") or ""
    calls = [f"{c['function']['name']}({c['function']['arguments'][:200]})" for c in m.get("tool_calls", [])]
    print(f"--- {m['role']}:", (text[-500:] if m["role"] == "assistant" else text[:300]), *calls, sep="\\n")
print("\\ndecision:", smoke["decision"]["status"], smoke["decision"]["winner"], "| gold:", golds[0])
""")

md("## Baseline: majority vote over independent solutions")
code("""
import json
import time
from grading import same
from swarm import run_vote

t0 = time.time()
votes = run_vote(problems, chat, AGENTS)
with open("votes.json", "w") as f:
    json.dump({"golds": golds, "votes": votes}, f)
print(f"votes done in {(time.time() - t0) / 60:.1f} min")
bill()
right = [same(v["answers"][i], g) for v, g in zip(votes, golds) for i in range(AGENTS)]
share = sum(right) / len(right)
print(f"single solutions right: {100 * share:.0f} % of {len(right)}; {sum(v['failed'] for v in votes)} calls failed, {sum(v['asked_again'] for v in votes)} asked again, "
      f"{sum(a is None for v in votes for a in v['answers'])} without a final answer (counted as wrong)")
if share > 0.85:
    print("These problems may be too easy for this model to show a difference. Consider a smaller model or harder problems.")
elif share < 0.2:
    print("These problems may be too hard for this model: the swarm can only choose among mostly wrong answers.")
""")

md("## Run the swarms")
code("""
import time
from swarm import Settings, run_swarms

settings = Settings(agents=AGENTS, quorum=QUORUM, accept_quality=ACCEPT_QUALITY)
t0 = time.time()


def checkpoint(records):
    with open("swarm.json", "w") as f:
        json.dump({"model": NAME, "settings": vars(settings), "datasets": DATASETS,
                   "seed": SEED, "golds": golds, "swarms": records}, f)


records = run_swarms(problems, chat, settings, seed=SEED, checkpoint=checkpoint)
checkpoint(records)
print(f"swarms done in {(time.time() - t0) / 60:.1f} min")
bill()
""")

md("## Results")
code("""
from swarm import analyze

text, summary = analyze(records, votes, golds, settings)
print(text)
with open("summary.json", "w") as f:
    json.dump({"model": NAME, "settings": vars(settings), **summary}, f, indent=1)
""")

md("""
**How to read it**

* **swarm, undecided -> leading option** is the fair comparison with the vote: every problem gets an answer, the decision where there is one, otherwise the option with the most support. **decided only** shows how good quorum decisions are when they happen.
* **cost per problem** is the fairest measure of effort where the endpoint reports it; otherwise use **generated tokens** (reasoning included).
* If the budget ran out, open swarms count as undecided and missing votes as wrong: raise `MAX_COST` before drawing conclusions.
* **tool calls with an error** shows whether the model can use the tools unaided; the most common errors are listed.
* **self-reported quality AUC** near 0.5 means the ratings the model writes into its tool calls do not tell right from wrong. Then `accept_quality` cannot filter wrong options and the swarm relies on independent agreement alone.
* **equivalent answers under different keys** splits support for one answer over several options. The boards here use an `option_key` that compares answers mathematically, so this should be near 0 %.
* `swarm.json` holds every conversation and board history, `votes.json` the baseline, and `summary.json` the numbers.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, HERE / "swarm.ipynb")
print("cells:", len(cells))
