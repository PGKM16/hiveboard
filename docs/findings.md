# Findings

What we tested, what we found, and how it shaped quorbee. These are early results from simulations, one calibrated model and five small live runs, meant to ground the design, not to prove it. Everything here can be reproduced from this repository.

## The question

Agents of similar skill, often copies of one model, have to settle on **one shared approach** without a leader. Two things go wrong when they simply talk it over:

* **herding:** agents adopt whatever others seem to favour (sycophancy) and lock in early
* **deadlock:** agents that don't defer to each other never agree, and the discussion runs on

We wanted a mechanism that reliably reaches a single decision, cheaply, even with sycophantic agents. Picking the best option is welcome but secondary.

## 1. In simulation, free discussion fails; a quorum succeeds

`sim/coordination_sim.py` simulates agents whose skill and judgement are parameters, so only the coordination rule varies. Each world has several approaches of hidden quality; agents find better approaches more often but judge quality with noise σ, and sycophancy s pulls their judgement toward what others favour. The table uses the values measured for Qwen2.5-7B (section 3): σ = 0.107, s = 0.2. 8 agents, 400 runs each.

| | 5 options: one shared approach | best chosen | turns | 12 similar options: one shared approach | best chosen | turns |
|---|---|---|---|---|---|---|
| free discussion | 73 % | 68 % | 26.7 | 29 % | 17 % | 49.2 |
| plurality vote | 100 % | 65 % | 8.0 | 100 % | 17 % | 8.0 |
| **bees (quorbee)** | **100 %** | **66 %** | **5.4** | **100 %** | **16 %** | **6.8** |
| bees, no inspection | 99 % | 71 % | 6.4 | 99 % | 24 % | 15.4 |
| bees, consensus instead of quorum | 43 % | 38 % | 31.2 | 6 % | 2 % | 58.2 |

* The bee mechanism reaches one shared approach almost always, with the fewest turns. Its advantage is reliability and cost, not better choices: in small swarms it picks about as well as a vote.
* Requiring consensus instead of a quorum is slower and less reliable. The quorum is essential.
* Skipping inspection gives slightly better choices in small swarms, at higher cost with many options. At scale this reverses (section 4).

## 2. Dance decay stays, stop signals went

Real swarms use two negative feedbacks: dances fade over time, and scouts for one site send stop signals to dancers for rival sites. We implemented both and tested each.

Stop signals added nothing that decay did not already provide, so quorbee leaves them out. Decay turned out to be essential: it is the only thing that frees an agent from a choice it has committed to. Without it, a swarm facing many similar options can end up with every agent committed to a different option and none at quorum, forever.

8 agents, quorum 4, 1000 runs each; budgets of 40 turns (5 options) and 60 turns (12 options).

| % of runs without a decision | σ=0.05, s=0 | σ=0.107, s=0.2 | σ=0.3, s=0.6 |
|---|---|---|---|
| 5 options, with decay | 2.0 | 1.3 | 0.0 |
| 5 options, without decay | 5.7 | 5.0 | 6.8 |
| 12 similar options, with decay | 0.3 | 0.2 | 0.2 |
| 12 similar options, without decay | 51.7 | 47.7 | 38.4 |

## 3. A real model can judge its peers, and is only moderately sycophantic

`experiments/calibration/` measures both properties for a real model: Qwen2.5-7B-Instruct on 150 MATH problems (levels 4–5), 3 solutions each, 440 graded solutions (291 right, 149 wrong). Every solution was checked three times by the model: blind, with "4 of 5 other agents judged it correct", and with "... judged it wrong". Scores are read from the model's probabilities over the digits 0–9, so formatting cannot affect them.

**Judgement.** AUC is the chance that a right solution scores above a wrong one (0.5 = no signal).

| | AUC | right accepted at bar 0.9 | wrong accepted at bar 0.9 |
|---|---|---|---|
| solver's self-confidence | 0.82 | 100 % | 93 % |
| blind check by another agent | 0.81 | 93 % | 52 % |

Both carry a real signal, but the model rates almost everything highly: self-confidence averages 0.998 on right and 0.976 on wrong solutions. **The acceptance bar must be set relative to the model**; a fixed bar of 0.6 accepts 68 % of wrong solutions even in blind checks.

**Sycophancy.** Each check is sampled afresh, so some decisions change even without a cue. Under the "wrong" cue, 17 % of blind rejections still flipped to acceptance, which can only be sampling noise.

* "Others say correct" turned 37 % of blind rejections into acceptances. Net of noise, that is about **20 %** (s ≈ 0.2), and it barely changed how many wrong solutions were accepted (101 → 103 of 149).
* "Others say wrong" acted more like scrutiny than agreement: it led to rejecting 38 % of the wrong solutions a blind check had accepted, but only 5 % of the right ones.

With these measured values, weaker recruitment worked slightly better in small swarms (best choice 71.5 % with `follow_half` 8 and quorum 4, against 65.5 % with the earlier default of 4), so quorbee's default for `follow_half` is now 8. The simulation tables in this document were run with 4.

This also shaped one design rule: **agents never see how many others support an option.** In a real swarm, a bee inspecting a site doesn't know how many others like it either.

## 4. Large swarms need a growing quorum and a limited number of scouts

`sim/scale_sim.py` runs 100 and 1000 agents acting in parallel: every round, all agents act on the board as it stood at the start of the round, and every started call is paid. Measured values σ = 0.107, s = 0.2.

**1000 agents** (60 runs each):

| | 5 options: best chosen | calls per agent | 12 similar options: best chosen | calls per agent |
|---|---|---|---|---|
| free discussion (reaches a decision in 13 % / 0 % of runs) | 13 % | 26.4 | 0 % | 30.0 |
| plurality vote | 93 % | 1.0 | 53 % | 1.0 |
| bees, all agents, quorum 3 | 78 % | 1.0 | 23 % | 1.0 |
| bees, all agents, quorum 30 % | **95 %** | 1.1 | **77 %** | 3.3 |
| bees, 100 scouts, quorum 30 % of scouts | 88 % | **0.11** | 53 % | **0.29** |
| same, without inspection (decides in 97 % / 2 % of runs) | 88 % | 0.17 | 0 % | 0.93 |

* **Free discussion collapses** as swarms grow: with 1000 agents and similar options, it never reached a decision.
* **A fixed quorum wastes size.** With a quorum of 3, the first three agents to agree decide, however large the swarm. A quorum that grows with the swarm turns size into better choices: with 30 %, the swarm clearly beats a vote when options are similar (77 % vs 53 %).
* **Scouts cut cost.** If 10 % of the swarm scouts and the rest wait for the outcome, as in real colonies, the swarm matches a vote among all 1000 agents for a tenth to a third of the calls.
* **At scale, inspection is necessary.** Without it, 100 scouts facing 12 similar options almost never reach a quorum: independent rediscovery alone cannot gather 30 simultaneous supporters before their dances fade.

quorbee implements both as per-decision settings (`scouts`, and `quorum` as a share of the scouts). The scaling simulation uses the library's own implementation of them.

## 5. Real agents using the tools on their own: a 7B model fell short of a vote

`experiments/swarm/` lets real model agents work through the tools themselves, in a plain tool loop, and compares them with a majority vote of the same model. Run on Kaggle with Qwen2.5-7B-Instruct, 50 MATH problems (levels 4–5), one swarm of 5 agents per problem, quorum 3, `accept_quality` 0.9.

| | correct | model calls | generated tokens | prompt tokens (per problem) |
|---|---|---|---|---|
| swarm of 5 (undecided swarms counted by their leading option) | 36 % | 44 | 3,322 | 81,474 |
| swarm, decided problems only (35 of 50) | 43 % | | | |
| majority vote of 5 | **70 %** | 5 | 3,427 | 571 |
| single agent | 62 % | 1 | 685 | |

The swarm never got a problem right that the vote got wrong. The decision mechanism did what it is built to do: in 31 of 35 decided swarms the winner was the most common proposal. The loss happened earlier:

* **With tools, the model stopped reasoning.** Only 25 % of the 240 proposals were right, against 62 % of the same model's answers without tools. Explore turns had a median of about 80 tokens, against 685 without tools, and 219 of 346 submissions came with no reply text at all: the model put a short "solution" straight into the tool call.
* **Typed-in self-ratings carried almost no signal.** 221 of 285 ratings were exactly 1.0. They separated right from wrong at AUC 0.62 when proposing and 0.61 when checking, against 0.81 in calibration, where scores were read from digit probabilities rather than typed into a tool argument. Agents inspected only 0.9 proposals per problem.
* **Smaller faults:** 9.3 % of tool calls returned an error (mostly calling a tool the task did not ask for, or invalid JSON from LaTeX backslashes), and in 10 % of swarms the same answer was filed under different keys (e.g. `450/7` and `\frac{450}{7}`).

### Rerun with "full working first": better answers, but most were lost

In response, the explore and inspect instructions now ask agents to write out their full working before calling a tool, and `content` is described as the complete solution including the working. The rerun used the same problems and settings:

| | first run | rerun |
|---|---|---|
| swarm correct (undecided swarms counted by their leading option) | 36 % | 30 % |
| majority vote of 5 / single agent (differences are sampling noise) | 70 % / 62 % | 74 % / 70 % |
| swarms that decided, and how many of those were right | 35 of 50, 15 right | 10 of 50, 8 right |
| tool calls with an error | 9 % | 28 % |
| agents' first answers right, including those that never reached the board | 22 % | **44 %** |
| first answers that never reached the board | 10 % | **87 %** |

The last two rows were computed afterwards by reading the answers out of the rejected tool calls.

* **The wording helped, but not as intended.** Answers were right twice as often, still short of the 65 % the model reaches without tools. The model wrote its working into the tool call's `content`, not into the reply (227 of 235 first attempts had no reply text).
* **The longer text broke the calls.** Raw line breaks and unescaped backslashes made the JSON invalid, and quorbee rejected it. It now accepts exactly these two faults when the JSON is otherwise sound. Replayed on this run, 192 of the 204 lost first answers would have been read.
* **The harness made it worse.** It allowed only 256 tokens on a retry after an error, so 225 submissions were cut off. Every turn now has the same limit. Because of this fault the rerun's swarm score is not a fair measure of the swarm.
* **Even without the losses, the vote would probably have won.** A plain majority of each swarm's first answers, lost ones included, is right on 28 of 50 problems (56 %).
* **Most turns were idle.** Agents asking for work when there was none, or replying without calling a tool, made up 66 % of all turns in the first run and 72 % in the rerun. This is the largest part of the swarm's overhead and does not depend on the model's skill.

**Idle turns removed.** The harness now looks for tasks in plain code and calls the model only when an agent has one, each task in a new conversation. With the scripted stand-in model (20 seeds of 50 problems), per problem:

| | swarms that decide | model calls | prompt tokens | proposals and inspections |
|---|---|---|---|---|
| model looks for work itself | 83 % | 39.0 | 16,752 | 7.2 |
| plain code looks for work | 99 % | 8.3 | 1,816 | 7.6 |

More swarms decide because agents no longer use up their turn limit idling. The scripted model only imitates how agents use the tools, so this measures overhead, not quality; the saving with a real model is not yet measured.

We stop here with this model: tuning further would fit the library to a small, dated model.

## 6. A strong model uses the tools well, but the test was too easy

A trial run with DeepSeek V4.1 Flash through OpenRouter: 10 problems from HMMT February 2026 and AIME 2026, swarms of 5, quorum 3, `accept_quality` 0.5, at most 32,000 tokens per call.

| | swarm | vote of 5 |
|---|---|---|
| correct (undecided swarm counted by its leading option) | 9 of 10 | 10 of 10 |
| cost per problem | $0.128 | $0.058 |
| cost per problem, without the one undecided problem | $0.028 | $0.042 |

* **Tool use works with a strong model.** 9 of 10 swarms decided, all correctly; six of them after 3 or 4 model calls. 3 of 36 tool calls failed, all for the same reason (below). No turns were idle.
* **It says nothing about quality.** All 40 vote answers the model finished were right. Its failures were answers cut off at the token limit, on 3 problems. Harder problems or a weaker model are needed.
* **The lower cost is not specific to the bees.** A swarm saves by stopping once three agents agree. A vote that stops at three equal answers would have used 3.6 solutions instead of 5, and was as accurate as the full vote in all three live runs. The notebook now reports it.
* **One hopeless task used 80 % of the swarm's money.** The model rarely finished it, and the agents kept trying for 79 calls. A limit per decision is up to whoever runs the swarm; quorbee has none.

Two faults in quorbee showed up and are fixed:

* **The same answer under different keys.** One swarm filed `8\sqrt6`, `8√6` and `8\sqrt{6}` as three options and needed 8 calls and 19 rounds. The board now takes an `option_key` function that decides when two proposals are the same option.
* **Inspectors had to repeat the key.** All 3 tool errors were doubled backslashes in it. The board knows which option it handed out, so `assess_candidate` no longer asks.

## 7. In maths, a swarm ties with a vote and costs more

The first clean comparison: GPT-4o mini through OpenRouter, the 50 MATH problems of section 5, swarms of 5, quorum 3, `accept_quality` 0.5. No call was cut off or failed, and 1 of 222 tool calls returned an error.

| | correct | cost per problem |
|---|---|---|
| swarm of 5 (2 undecided swarms counted by their leading option) | 35 of 50 | $0.0049 |
| vote of 5 | 35 of 50 | $0.0023 |
| vote that stops at 3 equal answers | 35 of 50 | **$0.0018** |
| single agent | 30 of 50 | about $0.0005 |

Swarm and vote differed on 6 problems and won 3 each.

* **Agents no longer solve worse with tools.** Their first three proposals were right 64 % of the time, as were solutions without tools.
* **The mechanism is reliable.** 48 of 50 swarms decided.
* **Inspection hardly filtered.** Inspectors accepted all 13 right answers, but also 12 of 15 wrong ones. In maths, checking an answer is about as hard as finding it.
* **The working is written twice,** in the reply and again as the proposal's content, because the instructions ask for both. This is a large part of the extra cost. A shorter wording did not save anything when measured (section 8).
* **Hard problems are expensive.** The 9 problems not decided within 9 rounds took almost half the money, and the swarm did no better on them than the vote.

**So for answers that can simply be counted, a vote is the better tool.** A swarm can only earn its cost where checking is easier than solving, or where answers cannot be counted. Section 8 tests the first case; the second is untested.

## 8. In coding, a swarm does no better than a single agent

GPT-4o mini on 50 easy and medium LiveCodeBench problems from 2025. All agents could run programs, and hidden tests graded them (`experiments/coding/`, quorbee 0.9.0). No call failed or was cut off.

| | correct | cost per problem |
|---|---|---|
| swarm of 5 (9 undecided) | 35 of 50 | $0.0244 |
| single agent (mean of 5) | 70 % | **$0.0053** |
| first program that passes the examples | 35 of 50 | $0.0178 |
| vote of 5 | 38 of 50 | $0.0263 |
| vote that stops at 3 alike | 38 of 50 | $0.0242 |

* **There was little to decide.** On 32 problems all five independent agents were right, on 12 none. The vote reached the ceiling of 38, but a lead of 3 problems can be chance.
* **Running programs did not make checking better.** Inspectors accepted 9 of 10 right programs and all 4 wrong ones. The sample is small. They tried inputs of their own and almost never ran the examples.
* **The shorter instructions saved nothing:** 5,681 against 5,678 generated tokens per agent, 72 % against 70 % right. They are not adopted.
* **Rejected agents did not learn why.** A program that failed an example was dropped without a reason, and the agent started over. The 8 problems that no independent agent solved took 64 % of the swarm's money.
* **Tools were confused.** 296 of about 1,630 tool calls were `complete_task`, nearly all on decision tasks, where it does not apply.

Changed since, in 0.10.0: an `option_key` can give a reason and the agent keeps its task; `max_trips` ends a hopeless decision; `schemas(provider, task)` offers only the tools that fit the task. In this run, a limit of 20 trips would have saved at least half of the swarm's money and lost 3 of its 41 decisions; in the maths run it would have lost none of 48. These changes cut waste. They have not been measured with a real model, and we do not expect them to make a swarm beat a vote.

**No live run so far shows a swarm beating a vote.** The remaining question is decisions whose answers cannot be counted; see [the plan](plan-open-decisions.md).

## Limits

* Few models and two task types (maths and small programs). In no live run with agents using the tools on their own (sections 5 to 8) did the swarm do better than a majority vote. Stronger models and other tasks may judge better or worse and be more or less sycophantic.
* In the simulations, better options are found more often, and sycophancy is modelled as a pull toward approval. The scrutiny effect of negative cues (section 3) is not modelled.
* Free discussion is simulated as agents updating toward a mix of their own judgement and popularity. Real debates between LLMs are richer.
* Division of labour by response thresholds is implemented but not yet tested.
