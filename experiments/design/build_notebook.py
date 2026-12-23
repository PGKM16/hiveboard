"""Assemble the self-contained notebook for step 1 of docs/plan-open-decisions.md.

    pip install nbformat && python experiments/design/build_notebook.py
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
# quorbee: can agents tell good designs from bad ones?

For answers that can be counted or tested, a vote or a single agent did as well as a swarm. What is left are open-ended decisions. This is step 1 of the plan (`docs/plan-open-decisions.md`), **without any swarm**: a swarm can only help if

1. independent proposals differ enough in quality, and
2. agents can tell good ones from bad ones without testing them.

Agents design a small policy (for a cache, a lift, a shop's orders, ...) for 24 situations. A simulator they do not know of scores each design afterwards. The limits for going on were fixed before the first run. The last line of each result says GO or STOP.

**Setup:** *Internet on*, no GPU. Add your OpenRouter key under *Add-ons → Secrets* as `OPENROUTER_API_KEY` and attach it. The notebook runs programs the models write; Kaggle's throwaway machine is the right place for that, your own computer is not.
""")
code("""
MODELS = {                              # OpenRouter model -> the most to spend on it, in dollars
    "openai/gpt-4o-mini": 1.5,
    "deepseek/deepseek-v4.1-flash": 4.0,
}
DESIGNS = 10                            # independent designs per situation
RATINGS = 3                             # fresh agents that rate each design
MAX_TOKENS = 16000                      # most tokens per model call, reasoning included
SEED = 0

BASE_URL = "https://openrouter.ai/api/v1"
KEY_NAME = "OPENROUTER_API_KEY"
""")
code("!pip install -q math-verify openai")

md("## Code (embedded, so nothing needs uploading)")
code("import os\nos.makedirs('quorbee', exist_ok=True)")
for name in ["__init__.py", "board.py", "nest.py", "providers.py", "store.py", "tools.py", "mcp.py"]:
    code(f"%%writefile quorbee/{name}\n" + (HB / "quorbee" / name).read_text())
for path in ["calibration/grading.py", "swarm/swarm.py", "coding/sandbox.py", "coding/coding.py",
             "design/worlds.py", "design/references.py", "design/tasks.py", "design/design.py"]:
    code(f"%%writefile {path.split('/')[1]}\n" + (HB / "experiments" / path).read_text())

md("## Check the harness first (scripted stand-in models, about a minute, free)")
code("""
import sandbox
from design import dry_run
print("programs run with:", sandbox._wrapper())
print(dry_run())
""")

md("## Models")
code("""
import json, urllib.request
from openai import OpenAI
from swarm import OpenAIChat

try:
    from kaggle_secrets import UserSecretsClient
    key = UserSecretsClient().get_secret(KEY_NAME)
except ImportError:  # not on Kaggle
    key = os.environ[KEY_NAME]
listed = {m["id"]: m for m in json.load(urllib.request.urlopen(BASE_URL + "/models"))["data"]}
prices = {}
for model in MODELS:
    if model not in listed:
        for i in sorted(listed):
            if i.startswith(model.split("/")[0] + "/"):
                print("available:", i)
        raise SystemExit(f"{model} is not on OpenRouter; pick one from the list above")
    prices[model] = tuple(float(listed[model]["pricing"][k]) for k in ("prompt", "completion"))
    print(f"{model}: ${prices[model][0] * 1e6:.3f} in, ${prices[model][1] * 1e6:.3f} out per million tokens, limit ${MODELS[model]:.2f}")
client = OpenAI(base_url=BASE_URL, api_key=key, timeout=900, max_retries=0)  # OpenAIChat retries itself
""")

md("## Run\n\nEvery paid stage is saved as soon as it is done.")
code("""
from design import experiment
from tasks import TASKS

results = {}
for model, limit in MODELS.items():
    print("=" * 20, model)
    chat = OpenAIChat(client, model, max_tokens=MAX_TOKENS, budget=limit, prices=prices[model])

    def save(proposals, picks):
        with open(model.split("/")[-1] + ".json", "w") as f:
            json.dump({"model": model, "seed": SEED, "proposals": proposals, "picks": picks}, f)

    try:
        text, summary = experiment(chat, list(TASKS), DESIGNS, RATINGS, SEED, save=save)
    except Exception as e:  # one model's trouble should not cost the other one's result
        text, summary = f"failed: {type(e).__name__}: {e}", {}
    results[model] = {**summary, "spent": chat.spent}
    with open("summary.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"spent ${chat.spent:.2f} of ${limit:.2f}, {chat.calls} calls, {chat.cut_off} cut off, {chat.empty} without an answer, {chat.failed} failed")
    if chat.failed:
        print("last error:", chat.last_error)
    print()
    print(text)
""")
md("""
**How to read it**

* **score:** 0 is a simple standard policy, 1 a good one written by hand for the situation. More than 1 is possible.
* **GO** for a model means step 2 can be built for it. If both say **STOP**, no way of combining these agents' judgement can help, and quorbee should not promise better decisions.
* **INCOMPLETE** means the budget or failed calls left too many gaps. It is no result: raise the limit in `MODELS` and run again.
* **one agent reads all 5 and picks** does not count for GO or STOP. It is the main rival in step 2, so it is good to know early.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, HERE / "design.ipynb")
print("cells:", len(cells))
