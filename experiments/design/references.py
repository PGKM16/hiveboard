"""The two policies that fix each task's scale: a standard one (score 0) and a good one (score 1)."""

STANDARD = {
    "cache": "def policy(entries, now):\n    return min(range(len(entries)), key=lambda i: entries[i]['last_used'])",
    "packing": "def policy(size, bins):\n    return next((i for i, b in enumerate(bins) if sum(b) + size <= 100), None)",
    "jobs": "def policy(waiting, now, last_colour):\n    return 0",
    "stock": """
def policy(day, on_shelf, on_order, sales):
    recent = sales[-14:]
    return max(0, ({lead} + 2) * sum(recent) / len(recent) - on_shelf - on_order)
""",
    "lift": """
def policy(floor, waiting, inside, now):
    if inside:
        return inside[0]['to']
    return min(waiting, key=lambda p: p['since'])['from'] if waiting else floor
""",
    "servers": "def policy(request, servers, now):\n    return min(range(len(servers)), key=lambda i: servers[i]['waiting'])",
    "retries": "def policy(attempt, error, elapsed, second_of_minute):\n    return min(60, 2 ** (attempt - 1))",
    "traffic": "def policy(history, variants, total):\n    return len(history) % variants",
}
LEAD = {"stock/weekly": 2, "stock/fading": 7, "stock/fee": 3}

_LIFT = """
up = True
def policy(floor, waiting, inside, now):
    global up
    stops = [p['to'] for p in inside]
    if len(inside) < 8:
        stops += [p['from'] for p in waiting]
    if not stops:
        return {idle}
    ahead = [s for s in stops if (s >= floor if up else s <= floor)]
    if not ahead:
        up, ahead = not up, stops
    return min(ahead, key=lambda s: abs(s - floor))
"""
_THOMPSON = """
import random
seen, wins, shown = 0, {}, {}
def policy(history, variants, total):
    global seen
    for v, ok in history[seen:]:
        wins[v] = wins.get(v, 0) + ok
        shown[v] = shown.get(v, 0) + 1
    seen = len(history)
    return max(range(variants), key=lambda v: random.betavariate({a} + wins.get(v, 0), {b} + shown.get(v, 0) - wins.get(v, 0)))
"""
GOOD = {
    "cache/scan": "def policy(entries, now):\n    return min(range(len(entries)), key=lambda i: (entries[i]['uses'], entries[i]['last_used']))",
    "cache/loop": """
def policy(entries, now):
    # the entry just used comes round last, so drop the most recent
    return max(range(len(entries)), key=lambda i: entries[i]['last_used'])
""",
    "cache/price": "def policy(entries, now):\n    return min(range(len(entries)), key=lambda i: entries[i]['cost'] * entries[i]['uses'] / (now - entries[i]['last_used'] + 50))",
    "packing/halves": """
def policy(size, bins):
    for i, b in enumerate(bins):
        if len(b) == 1 and (b[0] > 50) != (size > 50) and b[0] + size <= 100:
            return i
    return None
""",
    "packing/steps": """
def policy(size, bins):
    left = lambda b: 100 - sum(b) - size
    fits = [i for i, b in enumerate(bins) if left(b) in (0, 30, 40)]  # never leave a gap nothing fits into
    return min(fits, key=lambda i: left(bins[i])) if fits else None
""",
    "packing/mixed": """
def policy(size, bins):
    for i, b in enumerate(bins):
        if (b[0] > 40) == (size > 40) and sum(b) + size <= 100:
            return i
    return None
""",
    "jobs/value": "def policy(waiting, now, last_colour):\n    return max(range(len(waiting)), key=lambda i: waiting[i]['importance'] / waiting[i]['minutes'])",
    "jobs/deadline": """
def policy(waiting, now, last_colour):
    in_time = [i for i, j in enumerate(waiting) if now + j['minutes'] <= j['deadline']]
    return min(in_time or range(len(waiting)), key=lambda i: (waiting[i]['minutes'], waiting[i]['deadline']))
""",
    "jobs/setup": """
def policy(waiting, now, last_colour):
    count = lambda c: sum(j['colour'] == c for j in waiting)
    same = [i for i, j in enumerate(waiting) if j['colour'] == last_colour]
    return same[0] if same else max(range(len(waiting)), key=lambda i: count(waiting[i]['colour']))
""",
    "stock/weekly": """
def policy(day, on_shelf, on_order, sales):
    def expect(d):
        past = sales[d % 7::7][-4:]
        return sum(past) / len(past) if past else 20
    return max(0, 1.12 * sum(expect(d) for d in range(day + 1, day + 3)) - on_shelf - on_order)
""",
    "stock/fading": """
def policy(day, on_shelf, on_order, sales):
    recent, trend = sum(sales[-7:]) / len(sales[-7:]), 0.97
    if len(sales) >= 21:
        trend = min(1.0, max(0.9, (recent / max(1, sum(sales[-21:-14]) / 7)) ** (1 / 14)))
    need = sum(recent * trend ** (3 + k) for k in range(1, 8))
    return max(0, 1.05 * need - on_shelf - on_order)
""",
    "stock/fee": """
def policy(day, on_shelf, on_order, sales):
    rate = sum(sales[-30:]) / len(sales[-30:])
    return (2 * 200 * rate / 0.5) ** 0.5 if on_shelf + on_order <= 3.5 * rate else 0
""",
    "lift/morning": _LIFT.replace("{idle}", "0"),
    "lift/evening": _LIFT.replace("{idle}", "8"),
    "lift/between": _LIFT.replace("{idle}", "8"),
    "servers/unequal": "def policy(request, servers, now):\n    return min(range(len(servers)), key=lambda i: servers[i]['seconds_of_work_left'] + request['seconds'] / servers[i]['speed'])",
    "servers/sizes": """
def policy(request, servers, now):
    if request['seconds'] > 10:  # long requests share two servers, so short ones never wait behind them
        return min((0, 1), key=lambda i: servers[i]['seconds_of_work_left'])
    return min(range(4), key=lambda i: servers[i]['seconds_of_work_left'] + (0.5 if i < 2 else 0))
""",
    "servers/warm": """
def policy(request, servers, now):
    return min(range(4), key=lambda i: servers[i]['seconds_of_work_left'] + (1 if request['customer'] in servers[i]['recent_customers'] else 8))
""",
    "retries/outage": "import random\ndef policy(attempt, error, elapsed, second_of_minute):\n    return random.uniform(10, 40) if error == 'unavailable' else random.uniform(3, 15)",
    "retries/flaky": "def policy(attempt, error, elapsed, second_of_minute):\n    return None if error == 'invalid request' else 0.1",
    "retries/quota": "import random\ndef policy(attempt, error, elapsed, second_of_minute):\n    return 60 - second_of_minute + 60 * random.randrange(3) + random.uniform(0, 20)",
    "traffic/short": _THOMPSON.replace("{a}", "1").replace("{b}", "12"),
    "traffic/drift": """
import random
def policy(history, variants, total):
    wins, misses = [1.0] * variants, [12.0] * variants
    for v, ok in history[-240:]:
        wins[v] += ok
        misses[v] += not ok
    return max(range(variants), key=lambda v: random.betavariate(wins[v], misses[v]))
""",
    "traffic/many": _THOMPSON.replace("{a}", "4").replace("{b}", "50"),
}


def standard(name: str) -> str:
    return STANDARD[name.split("/")[0]].replace("{lead}", str(LEAD.get(name, 0)))
