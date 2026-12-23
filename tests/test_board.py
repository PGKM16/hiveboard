import json

import pytest

from quorbee import (
    AUDITOR_TOOL_SPECS,
    AgentTools,
    AuditorTools,
    Board,
    BoardError,
    Config,
    NestSiteDecision,
    Rejected,
    anthropic_tools,
    openai_tools,
)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Rng:
    """random() returns scripted values (then `default`); choice() takes the first item."""

    def __init__(self, values=(), default=0.5):
        self.values, self.default = list(values), default

    def random(self):
        return self.values.pop(0) if self.values else self.default

    def choice(self, seq):
        return list(seq)[0]


def make(rng=None, **cfg):
    clock = Clock()
    return Board(Config(**cfg), clock=clock, rng=rng or Rng()), clock


# ---------------------------------------------------------------- division of labour
# With random() fixed at 0.5 an agent engages exactly when stimulus > threshold,
# because s^n / (s^n + theta^n) > 0.5  <=>  s > theta.


def test_response_function():
    board, _ = make(steepness=2)
    assert board.response_probability(1.0, 1.0) == pytest.approx(0.5)
    assert board.response_probability(2.0, 1.0) == pytest.approx(0.8)
    assert board.response_probability(0.0, 1.0) == 0.0


def test_stimulus_grows_until_task_is_taken():
    board, clock = make(growth_rate=0.1)
    tid = board.post_task("code", "write parser", priority=0.5)
    assert board.claim_next("a") is None
    clock.t = 6  # 0.5 + 0.6 = 1.1 > threshold 1.0
    assert board.claim_next("a")["task_id"] == tid


def test_low_stimulus_is_still_taken_sometimes():
    board, _ = make(rng=Rng([0.1]))
    board.post_task("code", "x", priority=0.5)  # P = 0.2
    assert board.claim_next("a") is not None


def test_learning_and_forgetting_create_specialists():
    board, _ = make(learn_rate=0.2, forget_rate=0.05)
    for _ in range(3):
        board.post_task("code", "x", priority=3)
        t = board.claim_next("a", types=["code"])["task_id"]
        board.complete_task("a", t, success=True)
        board.post_task("test", "y", priority=3)
        t = board.claim_next("a", types=["test"])["task_id"]
        board.complete_task("a", t, success=False)
    # code: -0.2 three times, +0.05 forgetting each time a test task was done (twice after first code)
    assert board.threshold("a", "code") == pytest.approx(1.0 - 0.6 + 0.05 * 3)
    assert board.threshold("a", "test") > 1.5
    board.post_task("code", "z", priority=0.8)
    assert board.claim_next("fresh", types=["code"]) is None
    assert board.claim_next("a", types=["code"]) is not None


def test_failed_task_returns_to_board():
    board, _ = make()
    t = board.post_task("code", "x", priority=2)
    board.claim_next("a")
    board.complete_task("a", t, success=False)
    assert board.claim_next("b")["task_id"] == t


def test_dependencies_gate_and_pass_results():
    board, _ = make()
    first = board.post_task("research", "find API", priority=2)
    second = board.post_task("code", "use API", priority=2, depends_on=[first])
    assert board.claim_next("a")["task_id"] == first
    assert board.claim_next("b") is None
    board.complete_task("a", first, True, "the API is /v2/items")
    view = board.claim_next("b")
    assert view["task_id"] == second
    assert view["dependency_results"] == {first: "the API is /v2/items"}


def test_blocking_tasks_get_extra_stimulus():
    board, _ = make(dependent_weight=0.5)
    a = board.post_task("code", "a")
    board.post_task("code", "b")
    board.post_task("code", "needs a", depends_on=[a])
    board.post_task("code", "also needs a", depends_on=[a])
    assert board.stimulus(a) == pytest.approx(2.0)
    assert board.claim_next("x")["task_id"] == a


def test_claimed_task_is_not_given_twice():
    board, _ = make()
    board.post_task("code", "x", priority=2)
    assert board.claim_next("a") is not None
    assert board.claim_next("b") is None


# ---------------------------------------------------------------- nest-site selection (model)


def nest(rng=None, clock=None, **cfg):
    base = dict(quorum=3, accept_quality=0.5, dance_max=1.0, attrition=0.25, follow_half=1.0)
    base.update(cfg)
    return NestSiteDecision(Config(**base), clock or Clock(), rng or Rng())


def test_first_agent_explores_because_nobody_dances():
    n = nest()
    assert n.next_action("a") == {"action": "explore"}


def test_same_answer_found_independently_is_one_site_and_reaches_quorum():
    n = nest(quorum=3)
    for agent in "abc":
        n.report_explore(agent, "42", f"solution by {agent}", 0.9)
    assert n.winner == "42"
    assert n.summary()[0]["discovered_by"] == 3


def test_poor_quality_means_no_dance_not_a_veto():
    n = nest()
    n.report_explore("a", "42", "s", 0.9)
    n.report_inspect("b", "42", 0.1)
    assert n.site_of("b") is None
    assert n.site_of("a") == "42"  # the advocate keeps dancing


def test_dance_strength_scales_with_quality_and_decays():
    clock = Clock()
    n = nest(clock=clock, attrition=0.25)
    n.report_explore("a", "42", "s", 0.8)
    assert n.strength("a") == pytest.approx(0.8)
    clock.t = 2
    assert n.strength("a") == pytest.approx(0.3)
    clock.t = 4
    assert n.strength("a") == 0.0 and n.site_of("a") is None  # attrition: falls silent
    assert n.next_action("a") == {"action": "explore"}  # and is free again


def test_following_probability_rises_with_dance_activity():
    # one dancer at strength 1.0 -> P(follow) = 1 / (1 + 1) = 0.5
    n = nest(rng=Rng([0.49, 0.0]))
    n.report_explore("a", "42", "proof", 1.0)
    assert n.next_action("b") == {"action": "inspect", "key": "42", "content": "proof"}
    n2 = nest(rng=Rng([0.51]))
    n2.report_explore("a", "42", "proof", 1.0)
    assert n2.next_action("b") == {"action": "explore"}


def test_sites_are_followed_in_proportion_to_dance():
    n = nest(rng=Rng([0.0, 0.7]))
    n.report_explore("a", "1", "one", 0.6)
    n.report_explore("b", "2", "two", 1.0)  # dances: 0.6 vs 1.0 -> pick 0.7 * 1.6 = 1.12 lands on "2"
    assert n.next_action("c")["key"] == "2"


def test_rival_sites_coexist_until_one_reaches_quorum():
    n = nest(quorum=2)
    n.report_explore("a", "1", "one", 0.9)
    n.report_explore("b", "2", "two", 0.9)
    assert n.site_of("a") == "1" and n.site_of("b") == "2" and n.winner is None
    n.report_inspect("c", "2", 0.8)
    assert n.winner == "2"


def test_quorum_counts_simultaneous_advocates():
    clock = Clock()
    n = nest(clock=clock, quorum=2, attrition=0.5)
    n.report_explore("a", "42", "s", 0.6)
    clock.t = 2  # a has fallen silent
    n.report_explore("b", "42", "s", 0.6)
    assert n.winner is None
    n.report_inspect("c", "42", 0.9)
    assert n.winner == "42"


def test_only_scouts_take_part_and_the_rest_get_nothing():
    n = nest(scouts=2)
    assert n.next_action("a") is not None and n.next_action("b") is not None
    assert n.next_action("c") is None  # scout places taken: c waits in the cluster
    assert n.is_scout("a") and not n.is_scout("c")


def test_scouts_keep_their_place_after_their_dance_fades():
    clock = Clock()
    n = nest(clock=clock, scouts=1, attrition=0.5)
    assert n.next_action("a") is not None
    n.report_explore("a", "42", "s", 1.0)
    clock.t = 3  # dance faded
    assert n.next_action("a") is not None and n.next_action("b") is None


def test_quorum_as_share_of_scouts():
    assert nest(scouts=100, quorum=0.3).quorum == 30
    assert nest(scouts=8, quorum=0.3).quorum == 3  # rounded up
    assert nest(quorum=4).quorum == 4
    with pytest.raises(ValueError):
        nest(quorum=0.3)  # a share needs a scout count
    n = nest(scouts=10, quorum=0.2)
    n.report_explore("a", "7", "s", 0.9)
    assert n.winner is None
    n.report_explore("b", "7", "s", 0.9)
    assert n.winner == "7"


# ---------------------------------------------------------------- nest-site selection (board)


def test_board_decision_with_scouts_and_share_quorum():
    board, _ = make(rng=Rng(default=0.0))
    d = board.post_task("design", "pick one", priority=5, decision=True, scouts=3, quorum=0.6)  # quorum 2
    for agent in ("a", "b", "c"):
        view = board.claim_next(agent)
        assert view is not None and view["task_id"] == d
    assert board.claim_next("d") is None  # not a scout: the decision is invisible to d
    assert all(k not in str(board.claim_next("e") or {}) for k in ("candidate", "key"))
    board.submit_candidate("a", d, "plan A", "A", 0.9)
    assert board.get_decision(d)["status"] == "open"
    board.submit_candidate("b", d, "plan A too", "A", 0.8)
    assert board.get_decision(d)["winner"] == "A"
    # d still gets the outcome the usual way: as the result of a task it depends on
    follow = board.post_task("build", "build it", priority=5, depends_on=[d])
    assert board.claim_next("d")["dependency_results"] == {d: "plan A"}


def test_board_rejects_bad_decision_settings():
    board, _ = make()
    with pytest.raises(BoardError):
        board.post_task("code", "x", scouts=5)  # not a decision
    with pytest.raises(BoardError):
        board.post_task("design", "x", decision=True, quorum=0.5)  # share without scouts


def test_per_decision_settings_do_not_change_the_board_default():
    board, _ = make()
    board.post_task("design", "big", decision=True, scouts=100, quorum=0.3)
    small = board.post_task("design", "small", decision=True)
    assert board._tasks[small].nest.quorum == 3 and board.config.scouts is None


def test_board_runs_a_decision_end_to_end():
    board, _ = make(quorum=2, rng=Rng([0.0, 0.0, 0.9]))
    d = board.post_task("math", "6*7?", priority=5, decision=True)
    a = board.claim_next("a")
    assert a["kind"] == "explore"
    assert board.submit_candidate("a", d, "6*7=42", "42", 0.9)["committed_to"] == "42"
    assert board.claim_next("a") is None  # still dancing
    b = board.claim_next("b")  # engages (0.0), dance 0.9 -> P(follow)=0.9/(0.9+8), rolls 0.9 -> explores
    assert b["kind"] == "explore"
    board.submit_candidate("b", d, "it is 42", "42", 0.8)
    result = board.get_decision(d)
    assert result["status"] == "done" and result["winner"] == "42" and result["result"] == "6*7=42"
    assert board.threshold("a", "math") < 1.0  # discoverers of the winner specialise


def test_board_inspect_flow_and_wrong_moves():
    board, _ = make(quorum=2, rng=Rng([0.0, 0.0, 0.0, 0.0]))
    d = board.post_task("math", "q", priority=5, decision=True)
    board.claim_next("a")
    board.submit_candidate("a", d, "sol", "7", 1.0)
    v = board.claim_next("b")  # dance 1.0 -> P(follow) 0.5, rolls 0.0 -> inspect
    assert v["kind"] == "inspect" and v["key"] == "7" and v["candidate"] == "sol"
    with pytest.raises(BoardError):
        board.submit_candidate("b", d, "x", "8", 1.0)  # was asked to inspect, not explore
    assert board.assess_candidate("b", d, 0.9)["winner"] == "7"


def test_late_report_after_decision_is_harmless():
    board, _ = make(quorum=1, rng=Rng([0.0]))
    d = board.post_task("math", "q", priority=5, decision=True)
    board.claim_next("a")
    board.claim_next("b")
    board.submit_candidate("a", d, "sol", "7", 1.0)
    assert board.submit_candidate("b", d, "other", "8", 1.0)["status"] == "done"
    assert board.get_decision(d)["winner"] == "7"


def test_invalid_moves_raise():
    board, _ = make()
    t = board.post_task("code", "x")
    with pytest.raises(BoardError):
        board.complete_task("a", t, True)
    with pytest.raises(BoardError):
        board.post_task("code", "y", depends_on=["nope"])


# ---------------------------------------------------------------- history


def test_history_records_who_did_what_in_order():
    board, clock = make(quorum=2, rng=Rng([0.0, 0.0, 0.0, 0.0]))
    w = board.post_task("code", "x", priority=2, agent_id="lead")
    board.claim_next("a", types=["code"])
    clock.t = 1
    board.complete_task("a", w, True, "done")
    d = board.post_task("math", "q", priority=5, decision=True)
    board.claim_next("b", types=["math"])
    board.submit_candidate("b", d, "sol", "7", 0.9)
    board.claim_next("c", types=["math"])
    board.assess_candidate("c", d, 0.8)
    actions = [(e["agent"], e["action"], e["task_id"]) for e in board.history()]
    assert actions == [
        ("lead", "posted", w), ("a", "claimed", w), ("a", "completed", w),
        (None, "posted", d), ("b", "explores", d), ("b", "proposed", d),
        ("c", "inspects", d), ("c", "assessed", d), (None, "decided", d),
    ]
    assert board.history()[2]["time"] == 1
    assert board.history(task_id=d)[-1]["key"] == "7"
    assert [e["seq"] for e in board.history(since=7)] == [8, 9]
    assert len(board.history(limit=2)) == 2


# ---------------------------------------------------------------- tools


def test_tools_return_errors_instead_of_raising():
    board, _ = make()
    tools = AgentTools(board, "a")
    assert "error" in tools.complete_task("t99", True)
    assert "error" in tools.call("nope", {})
    assert "error" in tools.call("complete_task", "{not json")


def test_tools_full_loop_with_json_arguments():
    board, _ = make()
    a, b = AgentTools(board, "a"), AgentTools(board, "b")
    tid = a.call("post_task", json.dumps({"type": "code", "description": "x", "priority": 2}))["task_id"]
    task = b.call("claim_next", "{}")["task"]
    assert task["task_id"] == tid
    assert b.call("complete_task", {"task_id": tid, "success": True, "result": "ok"})["status"] == "done"
    assert a.claim_next() == {"task": None}
    events = AuditorTools(board).call("read_history", {"task_id": tid})["events"]
    assert [(e["agent"], e["action"]) for e in events] == [("a", "posted"), ("b", "claimed"), ("b", "completed")]


def test_workers_cannot_see_the_history():
    tools = AgentTools(Board(), "a")
    assert not hasattr(tools, "read_history")
    assert "error" in tools.call("read_history", {})
    worker_text = json.dumps(openai_tools()).lower()
    assert "history" not in worker_text and "record" not in worker_text and "log" not in worker_text


def test_auditor_is_read_only():
    board, _ = make()
    auditor = AuditorTools(board)
    assert [f.__name__ for f in auditor.functions()] == [s["name"] for s in AUDITOR_TOOL_SPECS]
    assert not any(hasattr(auditor, n) for n in ("post_task", "claim_next", "complete_task", "submit_candidate"))
    d = board.post_task("math", "q", decision=True)
    assert auditor.call("get_decision", {"task_id": d})["status"] == "open"


def test_schemas_cover_every_function():
    tools = AgentTools(Board(), "a")
    names = [f.__name__ for f in tools.functions()]
    assert names == [t["function"]["name"] for t in openai_tools()]
    assert names == [t["name"] for t in anthropic_tools()]


def _number(proposal):
    """'7', '7.0' and '007' are one option; an answer that is no number is unusable."""
    try:
        value = float(proposal["key"])
    except ValueError:
        return None
    return next((k for k in proposal["known"] if float(k) == value), proposal["key"])


def test_option_key_files_equal_proposals_together():
    board = Board(Config(quorum=2, follow_half=1e9), option_key=_number)
    d = board.post_task("math", "q", priority=1e6, decision=True)
    for agent in "ab":
        assert board.claim_next(agent)["kind"] == "explore"
    assert board.submit_candidate("a", d, "x", "7", 1.0)["committed_to"] == "7"
    # the agent is told its own spelling, not that somebody else found this option before
    answer = board.submit_candidate("b", d, "y", "7.0", 1.0)
    assert answer["winner"] == "7" and answer["committed_to"] == "7.0"
    assert [s["key"] for s in board.get_decision(d)["sites"]] == ["7"]
    assert [e["key"] for e in board.history() if e["action"] == "proposed"] == ["7", "7"]


def test_option_key_sees_the_proposal_and_can_turn_it_down():
    seen = []
    board = Board(option_key=lambda p: seen.append(p) or _number(p))
    d = board.post_task("math", "q", priority=1e6, decision=True)
    board.claim_next("a")
    assert board.submit_candidate("a", d, "work", "seven", 1.0)["rejected"]
    assert seen == [{"task_id": d, "type": "math", "description": "q", "content": "work", "key": "seven", "known": []}]
    assert board.get_decision(d)["sites"] == [] and board.has_task("a")  # it can improve and try again
    assert board.submit_candidate("a", d, "work", "7", 1.0)["committed_to"] == "7"


def test_option_key_runs_again_when_another_option_arrives_meanwhile():
    board = Board(Config(quorum=2, follow_half=1e9))
    d = board.post_task("math", "q", priority=1e6, decision=True)
    board.claim_next("a"), board.claim_next("b")
    calls = []

    def slow(p):
        calls.append(p["known"])
        if len(calls) == 1:  # while a's proposal is being checked, b's arrives
            board.submit_candidate("b", d, "y", "7", 1.0)
        return _number(p)

    board._option_key = slow
    assert board.submit_candidate("a", d, "x", "7.0", 1.0)["winner"] == "7"
    assert calls == [[], [], ["7"]]


def test_a_failing_option_key_keeps_the_agents_task():
    def broken(proposal):
        raise RuntimeError("tests could not start")

    board = Board(option_key=broken)
    d = board.post_task("math", "q", priority=1e6, decision=True)
    board.claim_next("a")
    with pytest.raises(RuntimeError):
        board.submit_candidate("a", d, "x", "7", 1.0)
    assert board.has_task("a") and board.get_decision(d)["sites"] == []


def _picky(proposal):
    if "bug" in proposal["content"]:
        raise Rejected("test 2 fails: expected 4, got 5")
    return proposal["key"]


def test_a_rejected_agent_reads_the_reason_and_nothing_about_others():
    board = Board(Config(quorum=3, follow_half=1e9), option_key=_picky)
    d = board.post_task("code", "q", priority=1e6, decision=True)
    board.claim_next("a"), board.claim_next("b")
    board.submit_candidate("b", d, "fine", "b's idea", 1.0)
    answer = AgentTools(board, "a").submit_candidate(d, "bug", "x", 1.0)
    assert answer["rejected"] == "test 2 fails: expected 4, got 5" and "submit_candidate again" in answer["next"]
    assert set(answer) == {"task_id", "status", "rejected", "next"} and "b's idea" not in str(answer)
    assert board.submit_candidate("a", d, "gives up", None, 0.0)["committed_to"] is None
    assert not board.has_task("a")
    assert [e["action"] for e in board.history() if e["agent"] == "a"] == ["explores", "rejected", "proposed"]


def test_rejection_restarts_the_claim_timeout_and_revives_a_late_agent():
    now = [0.0]
    board = Board(Config(claim_timeout=10), clock=lambda: now[0], option_key=_picky)
    d = board.post_task("code", "q", priority=1e6, decision=True)
    board.claim_next("a")
    now[0] = 11.0
    assert not board.has_task("a")
    board.submit_candidate("a", d, "bug", "x", 1.0)
    assert board.has_task("a")
    now[0] = 20.0
    assert board.has_task("a")


def test_a_decision_ends_undecided_when_its_trips_are_used_up():
    board = Board(Config(quorum=3, follow_half=1e9, max_trips=2))
    d = board.post_task("x", "q", priority=1e6, decision=True)
    after = board.post_task("x", "next", priority=1e6, depends_on=[d])
    board.claim_next("a"), board.claim_next("b")
    assert board.claim_next("c") is None
    assert board.submit_candidate("a", d, "A", "A", 1.0)["status"] == "open"  # b is still at work
    assert board.submit_candidate("b", d, "B", "B", 1.0)["status"] == "undecided"
    decision = board.get_decision(d)
    assert decision["status"] == "undecided" and decision["winner"] is None and len(decision["sites"]) == 2
    assert board.claim_next("c") is None and board.task(after)["status"] == "open"  # nothing to build on
    assert board.history()[-1]["action"] == "stopped"


def test_the_last_trip_can_still_decide():
    board = Board(Config(quorum=2, follow_half=1e9, max_trips=2))
    d = board.post_task("x", "q", priority=1e6, decision=True)
    board.claim_next("a"), board.claim_next("b")
    board.submit_candidate("a", d, "A", "A", 1.0)
    assert board.submit_candidate("b", d, "A", "A", 1.0)["status"] == "done"


def test_rejections_count_as_trips():
    board = Board(option_key=_picky)
    d = board.post_task("code", "q", priority=1e6, decision=True, max_trips=3)
    board.claim_next("a")
    assert "next" in board.submit_candidate("a", d, "bug", "x", 1.0)
    last = board.submit_candidate("a", d, "bug", "x", 1.0)
    assert last["status"] == "undecided" and last["rejected"] and "next" not in last and not board.has_task("a")


@pytest.mark.parametrize("leave", ["release", "timeout"])
def test_an_agent_that_leaves_does_not_keep_a_spent_decision_open(leave):
    now = [0.0]
    board = Board(Config(max_trips=1, claim_timeout=10), clock=lambda: now[0])
    d = board.post_task("x", "q", priority=1e6, decision=True)
    board.claim_next("a")
    if leave == "release":
        board.release_task("a", d)
    else:
        now[0] = 11.0
        board.has_task("a")
    assert board.get_decision(d)["status"] == "undecided"


def test_max_trips_is_checked():
    with pytest.raises(BoardError):
        Board().post_task("x", "q", decision=True, max_trips=0)
    with pytest.raises(BoardError):
        Board().post_task("x", "q", max_trips=5)


def test_errors_name_the_right_tool():
    board = Board(Config(follow_half=1e9))
    d = board.post_task("x", "q", priority=1e6, decision=True)
    w = board.post_task("y", "q", priority=1e6)
    a = AgentTools(board, "a", types=["x"])
    a.claim_next()
    assert "submit_candidate" in a.complete_task(d, True)["error"]
    assert "submit_candidate" in a.assess_candidate(d, 1.0)["error"]
    assert "complete_task" in a.submit_candidate(w, "x", "x", 1.0)["error"]
    assert "claim_next" in AgentTools(board, "b").complete_task(d, True)["error"]


@pytest.mark.parametrize("kind,report", [("work", "complete_task"), ("explore", "submit_candidate"), ("inspect", "assess_candidate")])
def test_schemas_for_a_task_offer_only_its_own_report(kind, report):
    names = [t["function"]["name"] for t in AgentTools(Board(), "a").schemas("openai", {"kind": kind})]
    assert sorted(names) == sorted(["post_task", "release_task", report])
