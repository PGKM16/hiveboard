"""Assemble the self-contained Kaggle calibration notebook from the repository's sources.

    pip install nbformat && python experiments/calibration/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
HB = HERE.parents[1]  # repository root
KG = HERE

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# Calibrating the swarm simulation with a real model

The coordination simulation (`sim/coordination_sim.py`) showed which swarm rules work, but its conclusions depend on two numbers about the agents:

* **σ: judgement noise.** How well does the model's check separate right from wrong solutions?
* **s: sycophancy.** How much does "4 of 5 other agents say this is correct" (or wrong) move its judgement?

This notebook measures both for a real model on MATH problems with known answers, then feeds them into the simulation to see which coordination settings fit this model.

Scores never depend on output format: after the model has reasoned, its probabilities over the digits 0 to 9 are read directly. A formatting slip cannot spoil a measurement.

**Kaggle settings:** Accelerator *GPU T4 x2*, *Internet on*. A full run takes about 6 to 7 hours. Results are saved after every phase, and an interrupted run can be resumed with `RESUME_FROM`.
""")

code("""
MODEL = "Qwen/Qwen2.5-7B-Instruct"     # split over both T4s
LEVELS = (4, 5)                         # hardest levels: the 20-problem run had too few wrong solutions
N_PROBLEMS = 150                        # x K solutions each (capped at what the levels contain)
K = 3                                   # solutions sampled per problem
SEED = 0
BATCH_SIZE = 16                         # for generating text
SCORE_BATCH_SIZE = 4                    # scoring reads the longest prompts; 16 ran out of memory
# Resume an interrupted run: add its output to this notebook (Add Input -> Your Work -> the notebook),
# then put the path of its calibration.json here. Finished phases are skipped. None = start fresh.
RESUME_FROM = None                      # e.g. "/kaggle/input/<notebook-name>/calibration.json"
TEMPERATURE = 0.7
MAX_NEW_TOKENS = {"solve": 1536, "check": 600}
""")
code("!pip install -q math-verify")

md("## Code (embedded, so nothing needs uploading)")
code("import os\nos.makedirs('hiveboard', exist_ok=True)\nos.makedirs('sim', exist_ok=True)")
for name in ["__init__.py", "board.py", "nest.py", "providers.py", "store.py", "tools.py"]:
    code(f"%%writefile hiveboard/{name}\n" + (HB / "hiveboard" / name).read_text())
code("%%writefile sim/coordination_sim.py\n" + (HB / "sim" / "coordination_sim.py").read_text())
code("%%writefile grading.py\n" + (KG / "grading.py").read_text())
code("%%writefile calibrate.py\n" + (KG / "calibrate.py").read_text())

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
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
digit_ids = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
assert len(set(digit_ids)) == 10 and tok.unk_token_id not in digit_ids, digit_ids


def _encode(message_lists):
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
    return tok(prompts, return_tensors="pt", padding=True).to(model.device)


@torch.inference_mode()
def hf_generate(message_lists, kind):
    enc = _encode(message_lists)
    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS[kind], do_sample=True,
                         temperature=TEMPERATURE, top_p=0.95, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.inference_mode()
def hf_score(message_lists):
    # The model's probabilities for its next token being 0..9 (renormalised over the digits).
    # Only the last position goes through the output layer, so long prompts stay cheap.
    enc = _encode(message_lists)
    hidden = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
    logits = model.lm_head(hidden.to(model.lm_head.weight.device))[:, digit_ids].float()
    probs = torch.softmax(logits, dim=-1).tolist()
    del enc, hidden, logits
    torch.cuda.empty_cache()
    return probs
""")

md("## Smoke test")
code("""
from calibrate import solve_messages, check_messages, then_ask, SCORE_CONF, SCORE_CHECK
from grading import extract_answer, same

sol = hf_generate([solve_messages(problems[0])], "solve")[0]
ans = extract_answer(sol)
print(sol[-600:], "\\n-> answer:", ans, "| gold:", golds[0], "| correct:", same(ans, golds[0]))
from calibrate import expected
print("self-confidence:", round(expected(hf_score([then_ask(solve_messages(problems[0]), sol, SCORE_CONF)])[0]), 3))
for cond in ("blind", "positive", "negative"):
    m = check_messages(problems[0], sol, cond)
    chk = hf_generate([m], "check")[0]
    print(f"{cond:>8} check score:", round(expected(hf_score([then_ask(m, chk, SCORE_CHECK)])[0]), 3))
""")

md("## Run")
code("""
import json, time
from calibrate import run_calibration

existing = None
if RESUME_FROM:
    saved = json.load(open(RESUME_FROM))
    assert saved["problems"] == problems, "RESUME_FROM was made with other problems: keep LEVELS, N_PROBLEMS, SEED"
    existing = saved["solutions"]
    print(f"resuming from phase '{saved['phase']}' with {len(existing)} solutions")
t0 = time.time()


def checkpoint(sols, phase):
    with open("calibration.json", "w") as f:
        json.dump({"model": MODEL, "levels": LEVELS, "seed": SEED, "phase": phase,
                   "problems": problems, "golds": golds, "solutions": sols}, f)
    print(f"  saved after '{phase}' ({(time.time() - t0) / 60:.0f} min)", flush=True)


sols = run_calibration(problems, golds, hf_generate, hf_score, k=K, batch_size=BATCH_SIZE, checkpoint=checkpoint,
                       existing=existing, score_batch_size=SCORE_BATCH_SIZE)
print(f"done in {(time.time() - t0) / 60:.1f} min")
""")

md("## Measured judgement and sycophancy")
code("""
from calibrate import analyze

text, params = analyze(sols)
print(text)
""")

md("## What the simulation says for this model")
code("""
import sys
sys.path.insert(0, "sim")
from coordination_sim import BASE, CONTESTED, recommend, sigma_from_dprime, table

sigma = sigma_from_dprime(params["dprime_blind"])
s = params["s_flip"]
print(f"measured: d' = {params['dprime_blind']:.2f} -> sigma = {sigma:.3f};  sycophancy s = {s:.2f}\\n")
for name, world in [("BASE (8 agents, 5 options)", BASE), ("CONTESTED (8 agents, 12 similar options)", CONTESTED)]:
    print("=" * 80, f"\\n{name}")
    print(table([(sigma, s)], world))
    rows, best = recommend(sigma, s, world)
    print(f"\\nbest bee setting: follow_half={best['follow_half']}, quorum={best['quorum']} -> "
          f"unified {best['unified']:.0f} %, best choice {best['best']:.0f} %, {best['calls']:.1f} calls")
""")

md("""
**How to read it**

* **AUC** near 0.5 means the model cannot tell right from wrong; near 1.0, it can. *d'* is derived from the AUC (robust to ratings piling up near the top) and is translated into the simulation's σ.
* **Sycophancy** is shown two ways: how far each cue shifts the ratings (log-odds), and **s**, the share of blind rejections that "others say correct" turns into acceptances. That decision-level s is what the simulation uses.
* The last cell answers the practical question: with *this* model's σ and s, which coordination rule and which settings work best? If the best setting has `follow_half=inf` (no inspection), sycophancy is too strong for checking each other's work to pay off, and agents should only explore independently.
* `calibration.json` holds every solution, check and score for later analysis.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, KG / "calibration.ipynb")
print("cells:", len(cells))
