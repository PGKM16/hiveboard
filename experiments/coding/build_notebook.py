"""Assemble the self-contained notebook for the coding experiment.

    pip install nbformat && python experiments/coding/build_notebook.py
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
# quorbee: swarms that write programs

In maths, checking an answer is about as hard as finding it, and a swarm only tied with a vote. Here a solution can be **checked by running it**. Each problem is a decision task: write a program that reads an input and prints the answer. Agents can run programs on the problem's examples and on inputs of their own. Hidden tests grade the outcome; nobody in the swarm sees them.

Compared with, from independent agents that have the same tools and instructions:

* a **single agent**,
* the **first program that passes the examples**: cheap, and the rule to beat,
* a **vote** by behaviour, also stopping at 3 programs that behave alike.

It also compares two wordings of quorbee's instructions: the current one makes agents write out their working twice.

**Setup:** *Internet on*, no GPU. Add your OpenRouter key under *Add-ons → Secrets* as `OPENROUTER_API_KEY` and attach it. The notebook runs programs the model writes; Kaggle's throwaway machine is the right place for that, your own computer is not.
""")
code("""
API_MODEL = "openai/gpt-4o-mini"        # its training data ends before these problems appeared (2025)
N_PROBLEMS = 50
DIFFICULTIES = ("easy", "medium")
MAX_COST = 4.0                          # dollars for the whole notebook
MAX_TOKENS = 8000                       # most tokens per model call, reasoning included
SEED = 0
AGENTS = 5                              # per swarm, and independent agents per problem
QUORUM = 3
OLD_WORDING_AGENTS = 2                  # independent agents per problem with quorbee's current wording; 0 = skip

BASE_URL = "https://openrouter.ai/api/v1"
KEY_NAME = "OPENROUTER_API_KEY"
""")
code("!pip install -q math-verify openai huggingface_hub")

md("## Code (embedded, so nothing needs uploading)")
code("import os\nos.makedirs('quorbee', exist_ok=True)")
for name in ["__init__.py", "board.py", "nest.py", "providers.py", "store.py", "tools.py", "mcp.py"]:
    code(f"%%writefile quorbee/{name}\n" + (HB / "quorbee" / name).read_text())
code("%%writefile grading.py\n" + (HB / "experiments" / "calibration" / "grading.py").read_text())
code("%%writefile swarm.py\n" + (HB / "experiments" / "swarm" / "swarm.py").read_text())
code("%%writefile sandbox.py\n" + (HERE / "sandbox.py").read_text())
code("%%writefile coding.py\n" + (HERE / "coding.py").read_text())

md("## Check the harness first (a scripted stand-in model, a few seconds)")
code("""
from coding import dry_run
import sandbox
print("programs run with:", sandbox._wrapper())
assert sandbox.run("print(int(input()) + 1)", "1")[:2] == ("ok", "2\\n"), sandbox.run("print(int(input()) + 1)", "1")
print(dry_run())
""")

md("""
## Problems

[LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite), its newest file (about 134 MB). Free of charge: the model is not called yet.
""")
code("""
import random
from collections import Counter
from huggingface_hub import hf_hub_download
from coding import load_livecodebench

path = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
pool = load_livecodebench(path, DIFFICULTIES)
assert len(pool) >= 10, f"only {len(pool)} usable problems found: the file's format may have changed"
problems = random.Random(SEED).sample(pool, min(N_PROBLEMS, len(pool)))
print(len(pool), "problems that read stdin ->", len(problems), "used:", dict(Counter(p.difficulty for p in problems)))
print("tests per problem: examples", sum(len(p.examples) for p in problems) / len(problems), "hidden", sum(len(p.hidden) for p in problems) / len(problems))
print(problems[0].text[:600])
""")

md("## Model")
code("""
import json, time, urllib.request
from openai import OpenAI
from swarm import OpenAIChat

try:
    from kaggle_secrets import UserSecretsClient
    key = UserSecretsClient().get_secret(KEY_NAME)
except ImportError:  # not on Kaggle
    key = os.environ[KEY_NAME]
prices = (0.0, 0.0)
if "openrouter.ai" in BASE_URL:
    listed = {m["id"]: m for m in json.load(urllib.request.urlopen(BASE_URL + "/models"))["data"]}
    usable = {i: m for i, m in listed.items() if "tools" in (m.get("supported_parameters") or [])}
    price = lambda m: tuple(float(m["pricing"][k]) for k in ("prompt", "completion"))
    if API_MODEL not in usable:
        for i, m in sorted(usable.items()):
            if i.startswith(API_MODEL.split("/")[0] + "/"):
                print(f"{i:55} ${price(m)[0] * 1e6:.3f} in, ${price(m)[1] * 1e6:.3f} out per million tokens")
        raise SystemExit(f"{API_MODEL} is not on OpenRouter or has no tool support; pick one from the list above")
    prices = price(usable[API_MODEL])
    print(f"{API_MODEL}: ${prices[0] * 1e6:.3f} in, ${prices[1] * 1e6:.3f} out per million tokens")
client = OpenAI(base_url=BASE_URL, api_key=key, timeout=600, max_retries=0)  # OpenAIChat retries itself
chat = OpenAIChat(client, API_MODEL, max_tokens=MAX_TOKENS, budget=MAX_COST, prices=prices)


def bill():
    print(f"so far: ${chat.spent:.2f} of ${MAX_COST:.2f}, {chat.calls} calls, {chat.cut_off} cut off, {chat.empty} without an answer, {chat.failed} failed")
    if chat.failed:
        print("last error:", chat.last_error)


def save(name, records):
    with open(name, "w") as f:
        json.dump({"model": API_MODEL, "settings": vars(settings), "seed": SEED, "problems": [p.id for p in problems], "records": records}, f)
""")

md("## Inputs to tell programs apart (one call per problem, shared by the swarm and the vote)")
code("""
from coding import analyze, coding_kit, run_alone, write_probes
from swarm import Settings, run_swarms

settings = Settings(agents=AGENTS, quorum=QUORUM, accept_quality=0.5, turns_per_task=10, max_turns=30)
probes, probe_cost = write_probes(problems, chat)
print("inputs per problem:", dict(Counter(map(len, probes))), f"${probe_cost:.4f}")
""")

md("## Independent agents")
code("""
kit = coding_kit(problems, probes)
alone = run_alone(problems, chat, settings, AGENTS, kit, SEED)
save("alone.json", alone)
bill()
""")

md("## Swarms")
code("""
swarms = run_swarms([p.text for p in problems], chat, settings, seed=SEED, checkpoint=lambda r: save("swarm.json", r), kit=kit)
save("swarm.json", swarms)
bill()
""")

md("## quorbee's current wording, for comparison (last, so a spent budget costs the least here)")
code("""
old = run_alone(problems, chat, settings, OLD_WORDING_AGENTS, coding_kit(problems, probes, short=False), SEED + 1) if OLD_WORDING_AGENTS else [[] for _ in problems]
save("alone_current_wording.json", old)
bill()
""")

md("## Results")
code("""
text, summary = analyze(problems, swarms, alone, old, settings)
with open("graded.json", "w") as f:
    json.dump(summary.pop("graded"), f)
with open("summary.json", "w") as f:
    json.dump({"model": API_MODEL, "settings": vars(settings), "probes": probes, "probe_cost": probe_cost, **summary}, f, indent=1)
print(text)
""")
md("""
**How to read it**

* **first that passes the examples** is the rule to beat. If the swarm is not more often right than this, its extra cost buys nothing here.
* **any of the independent agents right** is the ceiling for any way of choosing among their programs.
* **checks** shows whether agents that can run a program tell right from wrong ones. In maths they accepted 12 of 15 wrong answers.
* With 50 problems, differences below about 15 points are mostly chance; look at who is right where the other is wrong.
* If the budget ran out, unfinished boards count with their leading option or as wrong: raise `MAX_COST` before drawing conclusions.
* `swarm.json`, `alone.json`, `alone_current_wording.json` and `graded.json` hold every conversation and grade, `summary.json` the numbers.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, HERE / "coding.ipynb")
print("cells:", len(cells))
