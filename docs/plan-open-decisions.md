# Plan: can a swarm make a better open-ended decision?

Status: step 1 is built (`experiments/design/`), nothing has been run yet.

## The question

For answers that can be counted or tested, a vote or a single agent does as well as a swarm for less money (`findings.md`, sections 5 to 8). What is left is what quorbee was made for: several good but different solutions, no way to count them, and one has to be chosen.

Agreement alone is not worth paying for. One agent can decide and the others follow; that is always unanimous and almost free. **So the swarm has to choose better than that, for the same money.**

## The task: design choices whose quality can be measured afterwards

Judging "good design" with another model would only measure that model's taste. Instead, agents choose a design that is scored later by a simulator they never see:

* **Task:** a description of a situation, for example "a cache of 100 entries; most requests hit a few popular items, and once an hour a job reads everything once". Agents write a small policy function and explain why it suits the situation.
* **Score:** the policy runs on hidden workloads. The score is continuous (such as the hit rate), scaled so that 0 is a simple standard policy and 1 a good policy written by hand for that situation. Both are fixed before any model is asked, so scores can be compared between models and steps. Scores are kept between -1 and 2, so that one extreme design does not decide an average; a design that fails counts as -1.
* **Tasks:** 24, from 8 families with 3 situations each: cache eviction, bin packing, job scheduling, stock reordering, lift control, load balancing, retry timing, splitting traffic between variants.
* **No simulator for the agents.** They have to judge by reasoning, as with a real design decision. They are told that it cannot be tested beforehand. A policy that crashes on a tiny sample input is rejected with the error.
* **What counts as the same option:** policies that behave alike on fixed sample inputs. Most will differ, so agreement has to come from inspection, not from chance.

This covers decisions with a measurable outcome. It says nothing about matters of taste, such as wording or visual design.

## Step 1: is there anything to gain? (no swarm)

The coding test could not show much: on 44 of 50 problems, the independent agents were all right or all wrong. So first, cheaply:

1. Collect 10 independent proposals per task and score them.
2. Let 3 fresh agents rate each proposal without seeing its score or each other.

**Go on only if both hold:**

* Proposals differ enough: the best of 5 beats the average proposal by at least 0.15.
* Agents can tell: choosing the best-rated of 5 (one rating each) gains at least a quarter of that distance, and the 95 % interval over tasks excludes zero.

If agents cannot tell good from bad proposals, no way of combining their judgement can help, and we stop here. Run it with GPT-4o mini and one stronger model, since judgement is what matters. Step 2 only uses a model that passes; if neither does, there is no step 2.

The measured spread and noise then go into `sim/coordination_sim.py`. If the simulated swarm does not beat the rivals below, we do not pay for step 2.

## Step 2: the swarm against simple rivals

All get the same money per task, measured in dollars:

| Rival | How it works |
|---|---|
| One decides | a single agent's proposal; the others follow |
| **One picks** | as many proposals as the money buys, then one agent reads all and picks |
| Ratings | as many proposals as possible, each rated once; the highest rating wins |
| Swarm | 5 agents, quorum 3, `max_trips` 20 |

"One picks" is the rival to beat: it is what most people would build. Rivals reuse the proposals of step 1. The swarm runs 3 times per task.

## What counts as success and failure

Fixed now, before any data exist. The unit is the task (24), compared in pairs.

* **Success:** the swarm's mean score beats "one picks", and the 95 % interval of the difference excludes zero.
* **Failure:** anything else, including a tie. We then stop claiming that swarms decide better, and say so in the README.
* **Too many undecided:** a swarm without a decision scores as "one decides". More than 20 % undecided is a failure by itself, because reliable agreement is the promise.
* We do not change prompts, settings or tasks after seeing step 2 results and then report the better run. A changed version needs new tasks.

## If it fails

quorbee's other half, sharing out work by response thresholds, is implemented but untested. The next question would be whether many agents get through a real list of tasks faster or with less duplicated work than with a plain queue. That needs its own plan.

## Cost

Step 1 is 240 proposals and 720 ratings per model. At the prices of our earlier GPT-4o mini runs that is roughly $1. The stronger model costs more, depending on the choice; the notebook will have a hard limit. Step 2 is only priced once step 1 has given real numbers.
