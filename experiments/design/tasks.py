"""What the agents read: one text per situation. The names match worlds.py."""

_COMMON = """

The design is a Python function called policy, exactly as described above. It may use the standard library only. Variables at module level keep their values between calls. It cannot be tested beforehand, so careful reasoning has to do. It will be used as it is."""

_KIND = {
    "cache": """A cache holds at most 100 entries. When it is full and something new has to be stored, one entry must go. Goal: {goal}

def policy(entries, now): return the index (a whole number) of the entry to remove.
- entries: list of dicts with "key" (text), "loaded_at" and "last_used" (request numbers), "uses" (how often it was used since it was loaded, starting at 1) and "cost" (what loading it costs)
- now: number of the current request

The situation: """,
    "packing": """Items arrive one after the other and must be put into bins that hold 100 each. An item cannot be moved later, and bins stay open. About 400 items come in total. Goal: use as few bins as possible.

def policy(size, bins): return the index of the bin to put the item into, or None to start a new bin.
- size: size of the item that just arrived
- bins: list of the bins so far; each one is the list of the sizes already in it

The situation: """,
    "jobs": """One machine works on one job at a time and cannot interrupt it. Whenever it is free, it has to choose the next job from those waiting. Goal: {goal}

def policy(waiting, now, last_colour): return the index of the job to do next.
- waiting: list of dicts with "arrived" (time in minutes), "minutes" (how long the job takes, known exactly), "importance", "deadline" (time, or None) and "colour" (or None), in order of arrival
- now: current time in minutes
- last_colour: colour of the previous job, or None

The situation: """,
    "stock": """A shop decides at the end of every day how much of one product to order. What is ordered arrives {lead} days later, before the shop opens. Goal: keep the total cost low. Every customer sent away because the shelf is empty costs 8. Every item left on the shelf overnight costs {holding}. {fee}

def policy(day, on_shelf, on_order, sales): return how many to order (0 or more).
- day: number of the day, starting at 0
- on_shelf: items left at the end of today
- on_order: items ordered earlier that have not arrived yet
- sales: list of the demand on each day so far, today last

The situation: """,
    "lift": """One lift serves floors 0 to 15 and holds 8 people. It moves one floor per second. It opens its doors only at the floor it was told to go to, which takes 3 seconds; it passes the others. Goal: keep the average time from calling the lift to arriving low.

def policy(floor, waiting, inside, now): return the floor to go to (0 to 15). It is called every second while the lift is moving or idle, so the target can change on the way. Returning the current floor opens the doors there.
- floor: where the lift is now
- waiting: list of dicts with "from", "to" and "since" (second of the call), oldest first
- inside: the same for the people in the lift
- now: current second

The situation: """,
    "servers": """Four servers work through requests. Every new request must be given to one server at once and stays there; each server works through its requests in order. Goal: {goal}

def policy(request, servers, now): return the index of the server (0 to 3).
- request: dict with "seconds" (work it needs on a server of speed 1, or None if unknown) and "customer" (a number, or None)
- servers: list of dicts with "waiting" (requests not finished yet), "seconds_of_work_left" (time until it would be free), "speed" and "recent_customers" (the last 20 different customers it served)
- now: current time in seconds

The situation: """,
    "retries": """A program calls a service. When a call fails, it must decide how long to wait before it tries again. Many independent copies of the program run at the same time with the same policy and do not know of each other. Goal: {goal}

def policy(attempt, error, elapsed, second_of_minute): return the seconds to wait before the next attempt, or None to give up.
- attempt: number of calls made so far for this request, starting at 1
- error: text of the last error
- elapsed: seconds since the first call for this request
- second_of_minute: 0 to 60, the clock's current second

The situation: """,
    "traffic": """A website has several versions of a page. Each visitor sees one version and then buys or does not buy. Goal: as many purchases as possible over all visitors, including those you use for finding out which version is best.

def policy(history, variants, total): return the version to show next (0 to variants - 1).
- history: list of (version, bought) for all visitors so far, oldest first; bought is True or False
- variants: number of versions
- total: number of visitors there will be in all

The situation: """,
}
_HITS = "find as many requests as possible already in the cache."
_FAST = "keep the average time from a request's arrival to its completion low."
_FILL = {
    "cache/scan": (dict(goal=_HITS), "500 items are requested with very unequal popularity: a few are wanted all the time, most rarely. Several times a day a report runs for a while and reads hundreds of entries exactly once, which are never needed again."),
    "cache/loop": (dict(goal=_HITS), "Most requests come from a program that goes through the same 130 entries in the same order, over and over. In between, about one request in seven is for one of 500 other items, some of them popular."),
    "cache/price": (dict(goal="save as much loading cost as possible."), "500 items are requested with very unequal popularity. Three quarters of them are cheap to load (cost 1); the rest are slow database queries (cost 40). How popular an item is has nothing to do with its cost."),
    "packing/halves": ({}, "The items come in turns: 20 small ones (32 to 38), then 20 large ones (58 to 62), then small ones again, and so on."),
    "packing/steps": ({}, "Every item has size 30 or 40. Items of 30 are twice as common, in random order."),
    "packing/mixed": ({}, "About 60 % of the items have a size from 28 to 33, the others from 45 to 50, in random order."),
    "jobs/value": (dict(goal="keep the average of importance x (time from arrival to completion) low."), "Jobs take 1, 2, 5 or 20 minutes and have an importance of 1, 3 or 10, independent of their length. The machine is busy about 95 % of the time, so queues form."),
    "jobs/deadline": (dict(goal="finish as many jobs as possible by their deadline. How late a late job is does not matter."), "Jobs take 2, 4 or 10 minutes and are due 5 to 40 minutes after the earliest time they could be finished. More work comes in than the machine can do, by about a quarter, and every job has to be done in the end."),
    "jobs/setup": (dict(goal="keep the average time from arrival to completion low."), "Jobs take 2 to 6 minutes and come in five colours, at random. Changing to another colour takes 6 extra minutes for cleaning. On average a new job arrives every 5.6 minutes."),
    "stock/weekly": (dict(lead=2, holding="1", fee="Ordering itself is free."), "About 10 are sold on each weekday and about 40 on each of the two weekend days. The product is planned for 200 days. Day 0 is a Monday."),
    "stock/fading": (dict(lead=7, holding="1", fee="Ordering itself is free."), "The product is going out of fashion: it starts at about 200 a day and demand falls by a few per cent every day. It is planned for 100 days."),
    "stock/fee": (dict(lead=3, holding="0.5", fee="Every order placed costs 200, however large it is."), "Demand is steady at about 10 a day. The product is planned for 200 days."),
    "lift/morning": ({}, "An office building in the morning: nine out of ten people get in at floor 0 and go to one of the other floors. About one person calls every 11 seconds."),
    "lift/evening": ({}, "An office building in the evening: nine out of ten people get in at one of the upper floors and go to floor 0. About one person calls every 11 seconds."),
    "lift/between": ({}, "People go from any floor to any other. About one person calls every 14 seconds."),
    "servers/unequal": (dict(goal=_FAST), "Three servers have speed 1, the last one has speed 5. Requests need 0.5 to 1.5 seconds at speed 1, and about six arrive per second, so the servers are busy most of the time."),
    "servers/sizes": (dict(goal="keep the average of (time from arrival to completion) / (seconds of work the request needs) low, so a short request should not wait long."), "All servers have speed 1. One request in 25 needs 100 seconds, all others about 1 second. A new request arrives every 1.9 seconds on average."),
    "servers/warm": (dict(goal=_FAST), "All servers have speed 1. A request takes 4 seconds, but only 1 second on a server that has the customer among its recent_customers. There are 60 customers, and a new request arrives every 0.75 seconds on average."),
    "retries/outage": (dict(goal="keep the cost low. Every second until success costs 1, every call costs 1, and giving up costs 600."), "The service has just gone down and all 300 copies got their first error within the same second. The error is \"unavailable\" while it is down; it usually comes back after about a minute. It can handle 15 calls per second; further calls in that second fail with \"overloaded\". If far more arrive in one second, it goes down again for half a minute."),
    "retries/flaky": (dict(goal="keep the cost low. Every second until the request is settled costs 1, every call costs 5, and giving up on a request that could have succeeded costs 600."), "Calls fail for two reasons. \"timeout\" happens to about a third of all calls at random and says nothing about the next one. \"invalid request\" means the request itself is wrong; this concerns about one request in five."),
    "retries/quota": (dict(goal="keep the cost low. Every second until success costs 1, every refused call costs 6, and giving up costs 600."), "The service accepts 10 calls per minute from all copies together and refuses the others with \"limit reached\". The count starts again at every full minute of the clock. 40 copies start within the same 5 seconds, each with one request."),
    "traffic/short": ({}, "There are 4 versions and 2000 visitors. About 5 to 12 % of visitors buy, depending on the version."),
    "traffic/drift": ({}, "There are 3 versions and 2000 visitors. About 4 to 12 % of visitors buy. Which version is best changes a few times, because tastes change; nobody knows when."),
    "traffic/many": ({}, "There are 20 versions and 2000 visitors. Version 0 is today's page, with about 10 % buying. The others are new ideas: most are somewhat worse, a few may be better."),
}
TASKS = {name: _KIND[name.split("/")[0]].format(**fill) + text + _COMMON for name, (fill, text) in _FILL.items()}
