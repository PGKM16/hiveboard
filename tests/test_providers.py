"""Tool schemas and tool-call round trips for every supported model API.

Responses are written in each API's own shape, once as plain dicts (raw HTTP) and once as
attribute objects (SDK responses), so no SDK is needed to run these tests.
"""

import json
from types import SimpleNamespace as NS

import pytest

from hiveboard import PROVIDERS, TOOL_SPECS, AgentTools, AuditorTools, Board, tool_schemas
from hiveboard.providers import extract_calls

POST = {"type": "code", "description": "write it"}


class AlwaysEngage:
    """random() = 0: an agent always takes the open task, so claims are deterministic."""

    def random(self):
        return 0.0

    def choice(self, seq):
        return list(seq)[0]


def names(provider, schemas):
    if provider == "openai":
        return [s["function"]["name"] for s in schemas]
    if provider == "gemini":
        return [d["name"] for d in schemas[0]["function_declarations"]]
    if provider == "bedrock":
        return [s["toolSpec"]["name"] for s in schemas]
    return [s["name"] for s in schemas]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_schemas_name_every_tool(provider):
    worker = [s["name"] for s in TOOL_SPECS]
    assert names(provider, AgentTools(Board(), "a").schemas(provider)) == worker
    assert names(provider, tool_schemas(provider)) == worker
    auditor = AuditorTools(Board())
    assert names(provider, auditor.schemas(provider)) == [f.__name__ for f in auditor.functions()]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_worker_schemas_never_mention_the_history(provider):
    text = json.dumps(tool_schemas(provider)).lower()
    assert "history" not in text and "record" not in text and "log" not in text


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        tool_schemas("palm")


def test_gemini_schema_uses_the_openapi_subset():
    decls = {d["name"]: d for d in tool_schemas("gemini")[0]["function_declarations"]}
    assert "parameters" not in decls["claim_next"]  # Gemini rejects objects without properties
    key = decls["submit_candidate"]["parameters"]["properties"]["key"]
    assert key == {"type": "string", "nullable": True}
    assert decls["post_task"]["parameters"]["properties"]["depends_on"]["items"] == {"type": "string"}

    def no_type_lists(schema):
        assert not isinstance(schema.get("type"), list)
        for sub in schema.get("properties", {}).values():
            no_type_lists(sub)

    for d in decls.values():
        no_type_lists(d.get("parameters", {}))


# ---------------------------------------------------------------- responses in each API's shape


def openai_response(calls):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                        for i, (n, a) in enumerate(calls)
                    ],
                }
            }
        ]
    }


def responses_response(calls):
    return {
        "output": [{"type": "reasoning", "summary": []}]
        + [{"type": "function_call", "call_id": f"c{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(calls)]
    }


def anthropic_response(calls):
    return {
        "content": [{"type": "text", "text": "Let me look."}]
        + [{"type": "tool_use", "id": f"c{i}", "name": n, "input": a} for i, (n, a) in enumerate(calls)]
    }


def gemini_response(calls):
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"function_call": {"id": f"c{i}", "name": n, "args": a}} for i, (n, a) in enumerate(calls)]}}
        ]
    }


def bedrock_response(calls):
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "On it."}]
                + [{"toolUse": {"toolUseId": f"c{i}", "name": n, "input": a}} for i, (n, a) in enumerate(calls)],
            }
        }
    }


RESPONSES = {
    "openai": openai_response,
    "openai_responses": responses_response,
    "anthropic": anthropic_response,
    "gemini": gemini_response,
    "bedrock": bedrock_response,
}


def as_objects(value):
    """A dict response turned into attribute access, as SDK responses are (arguments stay dicts, as there)."""
    if isinstance(value, dict):
        return NS(**{k: v if k in ("input", "args") else as_objects(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_objects(v) for v in value]
    return value


def results(provider, messages):
    """Tool results in the reply messages, as (call id, result dict)."""
    if provider == "openai":
        return [(m["tool_call_id"], json.loads(m["content"])) for m in messages]
    if provider == "openai_responses":
        return [(m["call_id"], json.loads(m["output"])) for m in messages]
    (message,) = messages
    assert message["role"] == "user"
    if provider == "anthropic":
        return [(b["tool_use_id"], json.loads(b["content"])) for b in message["content"]]
    if provider == "bedrock":
        return [(b["toolResult"]["toolUseId"], b["toolResult"]["content"][0]["json"]) for b in message["content"]]
    return [(p["function_response"]["id"], p["function_response"]["response"]) for p in message["parts"]]


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("wrap", [lambda r: r, as_objects], ids=["dict", "sdk"])
def test_handle_runs_every_call_and_answers_in_the_same_format(provider, wrap):
    board = Board(rng=AlwaysEngage())
    a, b = AgentTools(board, "a"), AgentTools(board, "b")
    response = RESPONSES[provider]([("post_task", POST), ("claim_next", {})])
    out = results(provider, a.handle(wrap(response), provider))
    assert [cid for cid, _ in out] == ["c0", "c1"]
    task_id = out[0][1]["task_id"]
    assert out[1][1]["task"]["task_id"] == task_id  # calls run in order

    done = b.handle(wrap(RESPONSES[provider]([("complete_task", {"task_id": task_id, "success": True})])), provider)
    assert "error" in results(provider, done)[0][1]  # b never claimed it: the model is told so


@pytest.mark.parametrize("provider", PROVIDERS)
def test_no_tool_call_means_no_messages(provider):
    assert AgentTools(Board(), "a").handle(RESPONSES[provider]([]), provider) == []


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_errors_are_flagged_where_the_api_supports_it(provider):
    tools = AgentTools(Board(), "a")
    (message,) = tools.handle(RESPONSES[provider]([("release_task", {"task_id": "t9"})]), provider)
    block = message["content"][0]
    assert block.get("is_error") is True or block.get("toolResult", {}).get("status") == "error"


def test_handle_accepts_the_inner_message_or_content():
    tools = AgentTools(Board(), "a")
    msg = openai_response([("claim_next", {})])["choices"][0]["message"]
    assert len(tools.handle(msg, "openai")) == 1
    assert len(tools.handle(anthropic_response([("claim_next", {})])["content"], "anthropic")) == 1
    assert len(tools.handle(gemini_response([("claim_next", {})])["candidates"][0]["content"], "gemini")) == 1
    assert len(tools.handle(bedrock_response([("claim_next", {})])["output"]["message"], "bedrock")) == 1


def test_gemini_camel_case_and_missing_ids():
    response = {"candidates": [{"content": {"parts": [{"functionCall": {"name": "claim_next", "args": {}}}]}}]}
    (message,) = AgentTools(Board(), "a").handle(response, "gemini")
    reply = message["parts"][0]["function_response"]
    assert reply["name"] == "claim_next" and "id" not in reply and reply["response"] == {"task": None}


def test_empty_argument_string_means_no_arguments():
    # Some OpenAI-compatible servers send "" for tools without parameters.
    response = {"choices": [{"message": {"tool_calls": [{"id": "x", "function": {"name": "claim_next", "arguments": ""}}]}}]}
    (reply,) = AgentTools(Board(), "a").handle(response, "openai")
    assert json.loads(reply["content"]) == {"task": None}


def test_workers_cannot_reach_auditor_tools_through_a_response():
    board = Board()
    board.post_task("code", "x")
    (reply,) = AgentTools(board, "a").handle(openai_response([("read_history", {})]), "openai")
    assert "error" in json.loads(reply["content"])
    (reply,) = AuditorTools(board).handle(openai_response([("read_history", {})]), "openai")
    assert json.loads(reply["content"])["events"]


def test_extract_calls_reads_names_and_arguments():
    (call,) = extract_calls(anthropic_response([("post_task", POST)]), "anthropic")
    assert (call.id, call.name, call.arguments) == ("c0", "post_task", POST)
