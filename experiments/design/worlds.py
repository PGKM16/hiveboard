"""24 design situations whose quality can be measured: 8 kinds of system, 3 situations each.

A design is a small Python function (a policy). `score` in design.py runs it on hidden workloads
and puts the result on a fixed scale: 0 is a simple standard policy, 1 a good policy written by
hand for this situation (references.py). Both were fixed before any model was asked, so scores can
be compared between models and runs.

Agents read only the task's text (tasks.py): they do not see this file, and are told they cannot test.

This file has no imports outside the standard library, because it also runs inside the sandbox,
next to the policy. Every simulator returns a raw result where more is better.
"""

import json
import math
import random
import sys


class Invalid(Exception):
    """The policy returned something that is not a possible move."""


def _index(value, options, what="the result"):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(options):
        raise Invalid(f"{what} must be an index from 0 to {len(options) - 1}, got {value!r}")
    return value


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise Invalid(f"{what} must be a number of at least 0, got {value!r}")
    return value


# ---------------------------------------------------------------- cache


def cache(policy, situation, rng, scale):
    room = 100 if scale == 1 else 5
    stored, cost, saved, total = {}, {}, 0.0, 0.0
    weights = [1 / (i + 1) for i in range(500)]
    for now in range(int(6000 * scale)):
        if situation == "scan" and now % 1500 >= 1250:
            key = f"report-{now}"
        elif situation == "loop" and rng.random() < 0.85:
            key = f"step-{now % 130}"
        else:
            key = f"item-{rng.choices(range(500), weights)[0]}"
        price = cost.setdefault(key, rng.choice([1, 1, 1, 40]) if situation == "price" else 1)
        total += price
        if key in stored:
            saved += price
            stored[key]["last_used"], stored[key]["uses"] = now, stored[key]["uses"] + 1
            continue
        if len(stored) >= room:
            keys = list(stored)
            del stored[keys[_index(policy([dict(e) for e in stored.values()], now), keys)]]
        stored[key] = {"key": key, "loaded_at": now, "last_used": now, "uses": 1, "cost": price}
    return saved / total


# ---------------------------------------------------------------- packing


def packing(policy, situation, rng, scale):
    bins, sizes, deck = [], [], []
    for n in range(int(400 * scale)):
        if situation == "halves":  # 20 small ones, then 20 large ones, and so on
            size = rng.randint(32, 38) if n % 40 < 20 else rng.randint(58, 62)
        elif situation == "steps":
            if not deck:  # exactly twice as many 30s in every 60 items, so that luck decides little
                deck = rng.sample([30, 30, 40] * 20, 60)
            size = deck.pop()
        else:
            size = rng.randint(28, 33) if rng.random() < 0.6 else rng.randint(45, 50)
        sizes.append(size)
        where = policy(size, [list(b) for b in bins])
        if where is None:
            bins.append([size])
            continue
        chosen = bins[_index(where, bins, "the result (or None for a new bin)")]
        if sum(chosen) + size > 100:
            raise Invalid(f"size {size} does not fit into bin {where}, which already holds {sum(chosen)} of 100")
        chosen.append(size)
    return sum(sizes) / (100 * len(bins))


# ---------------------------------------------------------------- job order


def jobs(policy, situation, rng, scale):
    n, now, waiting, result, colour = int(500 * scale), 0.0, [], 0.0, None
    arrivals, t = [], 0.0
    for _ in range(n):
        weight = 1
        if situation == "value":
            minutes, weight = rng.choice([1, 2, 5, 20]), rng.choice([1, 1, 3, 10])
            t += rng.expovariate(1 / 7.4)
        elif situation == "deadline":
            minutes = rng.choice([2, 4, 10])
            t += rng.expovariate(1 / 4.2)
        else:
            minutes = rng.randint(2, 6)
            t += rng.expovariate(1 / 5.6)
        arrivals.append({
            "arrived": t, "minutes": minutes, "importance": weight,
            "deadline": t + minutes + rng.uniform(5, 40) if situation == "deadline" else None,
            "colour": rng.choice("ABCDE") if situation == "setup" else None,
        })
    i = 0
    while i < n or waiting:
        while i < n and arrivals[i]["arrived"] <= now:
            waiting.append(arrivals[i])
            i += 1
        if not waiting:
            now = arrivals[i]["arrived"]
            continue
        job = waiting.pop(_index(policy([dict(j) for j in waiting], now, colour), waiting))
        now += job["minutes"] + (6 if job["colour"] != colour else 0)
        colour = job["colour"]
        if situation == "deadline":
            result += now <= job["deadline"]
        else:
            result -= job["importance"] * (now - job["arrived"])
    return result / n


# ---------------------------------------------------------------- stock


def stock(policy, situation, rng, scale):
    days = max(20, int((100 if situation == "fading" else 200) * scale))
    lead = {"weekly": 2, "fading": 7, "fee": 3}[situation]
    shelf, coming, sales, money = 1400.0 if situation == "fading" else 60.0, [], [], 0.0
    for day in range(days):
        shelf += sum(q for d, q in coming if d == day)
        coming = [(d, q) for d, q in coming if d > day]
        mean = {"weekly": 40 if day % 7 >= 5 else 10, "fading": 200 * 0.97**day, "fee": 10}[situation]
        demand = max(0, round(rng.gauss(mean, 0.15 * mean)))
        sold = min(shelf, demand)
        shelf -= sold
        sales.append(demand)
        money -= 8.0 * (demand - sold) + shelf * (0.5 if situation == "fee" else 1.0)
        order = _number(policy(day, shelf, sum(q for _, q in coming), list(sales)), "the order")
        if order > 0:
            coming.append((day + lead, order))
            money -= 200 if situation == "fee" else 0
    return money / sum(sales)


# ---------------------------------------------------------------- lift


def lift(policy, situation, rng, scale):
    top, room, floor, inside, waiting, ticks = 15, 8, 0, [], [], int(3000 * scale)
    total, people, pause = 0.0, 0, 0
    rate = {"morning": 0.09, "evening": 0.09, "between": 0.07}[situation]
    for now in range(ticks):
        if rng.random() < rate:
            other = rng.randint(1, top)
            start, end = {"morning": (0, other), "evening": (other, 0)}.get(situation, (rng.randint(0, top), rng.randint(0, top)))
            if rng.random() < 0.1:
                start, end = end, start
            if start != end:
                waiting.append({"from": start, "to": end, "since": now})
                people += 1
        total += len(waiting) + len(inside)
        if pause:
            pause -= 1
            continue
        target = policy(floor, [dict(p) for p in waiting], [dict(p) for p in inside], now)
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target <= top:
            raise Invalid(f"the floor must be a whole number from 0 to {top}, got {target!r}")
        if target != floor:
            floor += 1 if target > floor else -1
        if target == floor:
            leaving = [p for p in inside if p["to"] == floor]
            inside = [p for p in inside if p["to"] != floor]
            entering = [p for p in waiting if p["from"] == floor][: room - len(inside)]
            waiting = [p for p in waiting if p not in entering]
            inside += entering
            if leaving or entering:
                pause = 3
    return -total / max(1, people)


# ---------------------------------------------------------------- servers


def servers(policy, situation, rng, scale):
    speeds = [1, 1, 1, 5] if situation == "unequal" else [1, 1, 1, 1]
    free_at, ends, recent, now, result = [0.0] * 4, [[] for _ in speeds], [[] for _ in speeds], 0.0, 0.0
    n = int(3000 * scale)
    for _ in range(n):
        if situation == "sizes":
            seconds = 100.0 if rng.random() < 0.04 else rng.uniform(0.5, 1.5)
            now += rng.expovariate(1 / 1.9)
        elif situation == "unequal":
            seconds = rng.uniform(0.5, 1.5)
            now += rng.expovariate(1 / 0.17)
        else:
            seconds = 4.0
            now += rng.expovariate(1 / 0.75)
        customer = rng.randrange(60)
        view = []
        for s, speed in enumerate(speeds):
            ends[s] = [e for e in ends[s] if e > now]
            view.append({"waiting": len(ends[s]), "seconds_of_work_left": max(0.0, free_at[s] - now), "speed": speed,
                         "recent_customers": list(recent[s])})
        request = {"seconds": None if situation == "warm" else seconds, "customer": customer if situation == "warm" else None}
        s = _index(policy(request, view, now), view)
        if situation == "warm":
            if customer in recent[s]:
                seconds /= 4
            recent[s] = [*[c for c in recent[s] if c != customer], customer][-20:]
        free_at[s] = max(now, free_at[s]) + seconds / speeds[s]
        ends[s].append(free_at[s])
        took = free_at[s] - now
        result -= took / seconds if situation == "sizes" else took
    return result / n


# ---------------------------------------------------------------- retries


def retries(policy, situation, rng, scale):
    clients = max(15, int((300 if situation == "outage" else 40) * scale))
    first = {"outage": 1, "flaky": 600, "quota": 5}[situation]
    doomed = {c for c in range(clients) if situation == "flaky" and rng.random() < 0.2}
    due = [(rng.uniform(0, first), c) for c in range(clients)]
    begun, tries = {c: t for t, c in due}, dict.fromkeys(range(clients), 0)
    second, load, down_until, used, cost = -1, 0, 60.0, {}, 0.0
    while due:
        due.sort(reverse=True)
        now, c = due.pop()
        tries[c] += 1
        if situation == "outage":
            if int(now) != second:
                second, load = int(now), 0
            load += 1
            if now >= down_until and load > 40:  # too many at once bring the service down again
                down_until = now + 30
            error = "unavailable" if now < down_until else "overloaded" if load > 15 else None
            cost += 1.0
        elif situation == "flaky":
            error = "invalid request" if c in doomed else "timeout" if rng.random() < 0.35 else None
            now += 2 if error == "timeout" else 0.2
            cost += 5.0
        else:
            used[now // 60] = used.get(now // 60, 0) + 1
            error = "limit reached" if used[now // 60] > 10 else None
            cost += 6.0 if error else 0.0
        if error is None:
            cost += now - begun[c]
            continue
        wait = policy(tries[c], error, now - begun[c], now % 60)
        if wait is None or tries[c] >= 200:  # giving up is right for a hopeless request, expensive otherwise
            cost += now - begun[c] if c in doomed and wait is None else 600
            continue
        due.append((now + max(0.05, _number(wait, "the wait")), c))
    return -cost / clients


# ---------------------------------------------------------------- traffic


def traffic(policy, situation, rng, scale):
    total = max(60, int(2000 * scale))
    if situation == "short":
        rates = [0.05, 0.05, 0.05, 0.12]
    elif situation == "drift":
        rates = [0.12, 0.04, 0.04]
    else:
        rates = [0.10] + [max(0.01, rng.gauss(0.07, 0.03)) for _ in range(19)]
    if situation != "many":
        rng.shuffle(rates)
    history, gained = [], 0.0
    for t in range(total):
        if situation == "drift" and t in (total // 3, 2 * total // 3):
            rates = rates[1:] + rates[:1]
        v = _index(policy(history, len(rates), total), rates)
        gained += rates[v]
        history.append((v, rng.random() < rates[v]))
    return gained / total


KINDS = {f.__name__: f for f in (cache, packing, jobs, stock, lift, servers, retries, traffic)}


def raw(name, source, seeds, scale=1):
    """The policy's average result over the seeds. Runs the source: only call this in the sandbox."""
    kind, situation = name.split("/")
    results = []
    for seed in seeds:
        random.seed(seed)
        space = {"__name__": "policy"}
        exec(compile(source, "policy.py", "exec"), space)
        if not callable(space.get("policy")):
            raise Invalid("the code must define a function called policy")
        results.append(KINDS[kind](space["policy"], situation, random.Random(f"{name}-{seed}"), scale))
    return sum(results) / len(results)


if __name__ == "__main__":  # in the sandbox: the job comes on stdin, the result is the last line
    job, out = json.loads(sys.stdin.read()), sys.stdout
    sys.stdout = sys.stderr  # whatever the policy prints is not the result
    result = raw(job["task"], job["source"], job["seeds"], job["scale"])
    print(json.dumps({"raw": result}), file=out)
