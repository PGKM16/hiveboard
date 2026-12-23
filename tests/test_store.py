"""Boards kept in a file, and claims of agents that stopped answering."""

import multiprocessing
import time

import pytest

from quorbee import Board, Config
from quorbee.store import StoreError


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class AlwaysEngage:
    """Agents always take the open task and always explore (random() = 0.9 > follow chance)."""

    def __init__(self, value=0.0):
        self.value = value

    def random(self):
        return self.value

    def choice(self, seq):
        return list(seq)[0]


def busy_board(path):
    board = Board.open(path, Config(quorum=2, accept_quality=0.5), rng=AlwaysEngage())
    research = board.post_task("research", "find it", agent_id="lead")
    board.post_task("code", "build it", depends_on=[research])
    decision = board.post_task("design", "pick one", decision=True)
    assert board.claim_next("a", ["research"])["task_id"] == research
    board.complete_task("a", research, True, "found")
    assert board.claim_next("b", ["design"])["kind"] == "explore"
    board.submit_candidate("b", decision, "use X", "X", 0.9)
    assert board.claim_next("c", ["code"])["task_id"] == "t2"
    return board, research, decision


def test_a_reopened_board_is_the_same_board(tmp_path):
    path = tmp_path / "board.db"
    board, research, decision = busy_board(path)
    before = (board.snapshot(), board.get_decision(decision), board.history(), board.thresholds("a"), board.task("t2"))
    board.close()

    again = Board.open(path, rng=AlwaysEngage())
    after = (again.snapshot(), again.get_decision(decision), again.history(), again.thresholds("a"), again.task("t2"))
    strip = lambda snap: [{k: v for k, v in t.items() if k != "stimulus"} for t in snap]  # time moved on a little
    assert strip(after[0]) == strip(before[0]) and after[1:] == before[1:]
    assert again.config.quorum == 2 and again.config.accept_quality == 0.5

    # ... and it carries on where it stopped: new ids, the open decision, the claimed task
    assert again.post_task("test", "check it") == "t4"
    assert again.complete_task("c", "t2", True, "built")["status"] == "done"
    action = again.claim_next("d", ["design"])  # b's dance survived the restart, so d is sent to inspect it
    assert (action["kind"], action["key"], action["candidate"]) == ("inspect", "X", "use X")
    assert again.assess_candidate("d", decision, 0.8)["winner"] == "X"
    again.close()
    assert Board.open(path).get_decision(decision)["winner"] == "X"


def test_new_settings_apply_to_new_decisions_only(tmp_path):
    path = tmp_path / "board.db"
    board, _, decision = busy_board(path)
    board.close()
    again = Board.open(path, Config(quorum=5))
    assert again.config.quorum == 5
    assert again._tasks[decision].nest.quorum == 2  # posted under quorum 2, keeps it
    again.close()
    assert Board.open(path).config.quorum == 5  # the new default is saved


def test_the_clock_resumes_so_dances_do_not_fade_while_closed(tmp_path):
    path = tmp_path / "board.db"
    board, _, decision = busy_board(path)
    strength = board._tasks[decision].nest.strength("b")
    board.close()
    time.sleep(0.3)
    again = Board.open(path)
    assert again._tasks[decision].nest.strength("b") == pytest.approx(strength, abs=0.002)


def hold(path, ready, done):
    board = Board.open(path)
    ready.set()
    done.wait(10)
    board.close()


def test_one_process_owns_a_board_file(tmp_path):
    path = str(tmp_path / "board.db")
    ctx = multiprocessing.get_context("spawn")
    ready, done = ctx.Event(), ctx.Event()
    other = ctx.Process(target=hold, args=(path, ready, done))
    other.start()
    try:
        assert ready.wait(20)
        with pytest.raises(StoreError):
            Board.open(path)
    finally:
        done.set()
        other.join(20)
    Board.open(path).close()  # free again once the other process let go


def test_a_board_in_memory_saves_nothing(tmp_path):
    board = Board()
    board.post_task("code", "x")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- claim timeouts


def timed(timeout=10.0, **cfg):
    clock = Clock()
    return Board(Config(claim_timeout=timeout, **cfg), clock=clock, rng=AlwaysEngage(0.9)), clock


def test_a_claim_held_too_long_goes_back_on_the_board():
    board, clock = timed()
    tid = board.post_task("code", "x", priority=5)
    assert board.claim_next("crashed")["task_id"] == tid
    clock.t = 5
    assert board.claim_next("other") is None  # still within the timeout
    clock.t = 11
    assert board.claim_next("other")["task_id"] == tid
    assert board.history()[-2] == {**board.history()[-2], "agent": None, "action": "expired", "held_by": "crashed"}
    with pytest.raises(Exception):
        board.complete_task("crashed", tid, True)  # someone else has it now
    assert board.complete_task("other", tid, True)["status"] == "done"


def test_a_late_agent_may_still_finish_if_nobody_took_over():
    board, clock = timed()
    tid = board.post_task("code", "x", priority=5)
    board.claim_next("slow")
    clock.t = 11
    board.claim_next("picky", types=["research"])  # triggers the expiry, takes nothing
    assert board.task(tid)["status"] == "open"
    assert board.complete_task("slow", tid, True, "late but fine")["status"] == "done"


def test_decision_actions_expire_and_late_reports_still_count():
    board, clock = timed(quorum=2)
    d = board.post_task("design", "pick", decision=True, priority=5)
    assert board.claim_next("slow")["kind"] == "explore"
    clock.t = 11
    assert board.claim_next("other")["kind"] == "explore"  # expiry ran; other explores
    assert board.submit_candidate("slow", d, "X it is", "X", 0.9)["committed_to"] == "X"
    assert board.submit_candidate("other", d, "X too", "X", 0.9)["winner"] == "X"


def test_no_timeout_by_default():
    clock = Clock()
    board = Board(clock=clock, rng=AlwaysEngage(0.0))
    board.post_task("code", "x", priority=5)
    board.claim_next("a")
    clock.t = 1e9
    assert board.claim_next("b") is None


def test_a_decision_keeps_its_trips(tmp_path):
    path = str(tmp_path / "b.db")
    board = Board.open(path, Config(max_trips=2, follow_half=1e9))
    d = board.post_task("x", "q", priority=1e6, decision=True)
    board.claim_next("a")
    board.submit_candidate("a", d, "A", "A", 1.0)
    board.close()
    again = Board.open(path)
    again.claim_next("b")
    assert again.submit_candidate("b", d, "B", "B", 1.0)["status"] == "undecided"
    again.close()
    assert Board.open(path).get_decision(d)["status"] == "undecided"


def test_option_key_is_passed_again_on_open(tmp_path):
    path = tmp_path / "b.db"
    upper = lambda p: p["key"].upper()
    board = Board.open(path, option_key=upper)
    d = board.post_task("x", "q", priority=1e6, decision=True)
    board.claim_next("a")
    board.close()
    again = Board.open(path, option_key=upper)
    again.submit_candidate("a", d, "c", "k", 1.0)
    assert again.get_decision(d)["sites"][0]["key"] == "K"
    again.close()
