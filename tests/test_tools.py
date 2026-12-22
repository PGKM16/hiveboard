import json

import pytest

from quorbee import AgentTools, Board
from quorbee.tools import parse_arguments


@pytest.mark.parametrize(
    "value",
    [
        {"content": 'line\nbreak, tab\t, "quotes", C:\\new\\folder, \\frac{1}{2}, \u00e9 \U0001f41d'},
        {"content": "\b\f"},
        {"n": 1.5, "x": None, "list": [1, "\\"]},
    ],
)
def test_valid_json_is_read_exactly_as_it_is(value):
    assert parse_arguments(json.dumps(value)) == value


@pytest.mark.parametrize(
    "text, content",
    [
        ('{"content": "def f():\n\treturn 1"}', "def f():\n\treturn 1"),  # raw line break and tab
        (r'{"content": "re.match(\d+\.\w)"}', r"re.match(\d+\.\w)"),
        (r'{"content": "C:\Users\bin\files"}', r"C:\Users\bin\files"),  # \U, \b and \f are no escapes here
        (r'{"content": "\(\frac{1}{2}\)"}', r"\(\frac{1}{2}\)"),
        (r'{"content": "a \"quote\" and \\ stay, \d too"}', r'a "quote" and \ stay, \d too'),
    ],
)
def test_badly_escaped_text_is_read_as_written(text, content):
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)
    assert parse_arguments(text) == {"content": content}


@pytest.mark.parametrize("text", ['{"content": "cut o', '{"content": "a\nb', "{content: 1}", '{"a": 1} {"b": 2}', '{"a": 1,', "text"])
def test_anything_else_stays_an_error(text):
    with pytest.raises(json.JSONDecodeError) as e:
        parse_arguments(text)
    with pytest.raises(json.JSONDecodeError) as original:
        json.loads(text)
    assert str(e.value) == str(original.value)


def test_a_badly_escaped_call_reaches_the_board():
    board = Board()
    tid = board.post_task("code", "x", priority=10, decision=True)
    tools = AgentTools(board, "a")
    while tools.call("claim_next")["task"] is None:
        pass
    answer = tools.call("submit_candidate", '{"task_id": "%s", "content": "first\nthen \\d+", "key": "k", "quality": 1}' % tid)
    assert answer["committed_to"] == "k"
    assert "error" in tools.call("submit_candidate", '{"task_id": "%s", "content": "cut' % tid)
