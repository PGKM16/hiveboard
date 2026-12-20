"""The MCP server, spoken to over real HTTP the way an MCP client does."""

import json
import urllib.error
import urllib.request

import pytest

from hiveboard import Board
from hiveboard.mcp import MCPServer, PROTOCOL_VERSIONS


class AlwaysEngage:
    def random(self):
        return 0.0

    def choice(self, seq):
        return list(seq)[0]


@pytest.fixture
def server():
    s = MCPServer(Board(rng=AlwaysEngage()), port=0, audit_token="audit-secret").start()
    yield s
    s.shutdown()


def post(server, path, body, headers=None, raw=False):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(
        server.url + path,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request) as response:
            text = response.read()
            return response.status, (json.loads(text) if text else None)
    except urllib.error.HTTPError as e:
        text = e.read()
        return e.code, (json.loads(text) if text else None)


def rpc(server, path, method, params=None, id=1, headers=None):
    status, body = post(server, path, {"jsonrpc": "2.0", "id": id, "method": method, "params": params or {}}, headers)
    assert status == 200, body
    return body


def call(server, path, name, arguments=None, headers=None):
    return rpc(server, path, "tools/call", {"name": name, "arguments": arguments or {}}, headers=headers)["result"]


AUDIT = {"Authorization": "Bearer audit-secret"}


def test_initialize_negotiates_the_protocol_version(server):
    result = rpc(server, "/mcp/a", "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["serverInfo"]["name"] == "hiveboard" and "tools" in result["capabilities"]
    future = rpc(server, "/mcp/a", "initialize", {"protocolVersion": "2099-01-01"})["result"]
    assert future["protocolVersion"] == PROTOCOL_VERSIONS[0]


def test_notifications_get_202_and_no_body(server):
    assert post(server, "/mcp/a", {"jsonrpc": "2.0", "method": "notifications/initialized"}) == (202, None)


def test_workers_see_worker_tools_and_nothing_about_others(server):
    result = rpc(server, "/mcp/a", "initialize", {"protocolVersion": "2025-06-18"})["result"]
    tools = rpc(server, "/mcp/a", "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["claim_next", "post_task", "complete_task", "release_task", "submit_candidate", "assess_candidate"]
    assert all(t["inputSchema"]["type"] == "object" for t in tools)
    text = json.dumps([result, tools]).lower()
    assert "history" not in text and "record" not in text and " log" not in text


def test_agents_share_one_board_and_keep_their_identity(server):
    task_id = call(server, "/mcp/alice", "post_task", {"type": "code", "description": "x"})["structuredContent"]["task_id"]
    claimed = call(server, "/mcp/bob", "claim_next")
    assert json.loads(claimed["content"][0]["text"])["task"]["task_id"] == task_id and not claimed["isError"]
    wrong = call(server, "/mcp/alice", "complete_task", {"task_id": task_id, "success": True})
    assert wrong["isError"]  # alice never claimed it
    done = call(server, "/mcp/bob", "complete_task", {"task_id": task_id, "success": True, "result": "ok"})
    assert done["structuredContent"]["status"] == "done"
    events = call(server, "/audit", "read_history", {"task_id": task_id}, headers=AUDIT)["structuredContent"]["events"]
    assert [(e["agent"], e["action"]) for e in events] == [("alice", "posted"), ("bob", "claimed"), ("bob", "completed")]


def test_types_in_the_address_restrict_what_an_agent_takes(server):
    call(server, "/mcp/a", "post_task", {"type": "code", "description": "x"})
    assert call(server, "/mcp/r?types=research,test", "claim_next")["structuredContent"] == {"task": None}
    assert call(server, "/mcp/c?types=code", "claim_next")["structuredContent"]["task"] is not None


def test_workers_cannot_reach_the_history(server):
    reply = rpc(server, "/mcp/a", "tools/call", {"name": "read_history", "arguments": {}})
    assert reply["error"]["code"] == -32602
    status, _ = post(server, "/audit", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert status == 401
    status, _ = post(server, "/audit", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, {"Authorization": "Bearer wrong"})
    assert status == 401
    names = [t["name"] for t in rpc(server, "/audit", "tools/list", headers=AUDIT)["result"]["tools"]]
    assert names == ["read_history", "get_decision"]


def test_worker_token_when_set():
    s = MCPServer(Board(), port=0, token="swarm").start()
    try:
        assert post(s, "/mcp/a", {"jsonrpc": "2.0", "id": 1, "method": "ping"})[0] == 401
        assert rpc(s, "/mcp/a", "ping", headers={"Authorization": "Bearer swarm"})["result"] == {}
        assert post(s, "/audit", {"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Authorization": "Bearer swarm"})[0] == 401
    finally:
        s.shutdown()


def test_bad_requests(server):
    assert post(server, "/mcp/a", b"{nope")[1]["error"]["code"] == -32700
    assert rpc(server, "/mcp/a", "resources/list")["error"]["code"] == -32601
    assert post(server, "/mcp/a", {"id": 1, "method": "ping"})[1]["error"]["code"] == -32600
    assert post(server, "/mcp/bad%21id", {"jsonrpc": "2.0", "id": 1, "method": "ping"})[0] == 404
    assert post(server, "/elsewhere", {"jsonrpc": "2.0", "id": 1, "method": "ping"})[0] == 404
    assert call(server, "/mcp/a", "complete_task", {"nonsense": 1})["isError"]


def test_foreign_browser_origins_are_refused(server):
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert post(server, "/mcp/a", ping, {"Origin": "https://evil.example"})[0] == 403
    assert post(server, "/mcp/a", ping, {"Origin": "http://localhost:3000"})[0] == 200


def test_batches(server):
    status, replies = post(
        server,
        "/mcp/a",
        [{"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}],
    )
    assert status == 200 and [r["id"] for r in replies] == [1, 2]


def test_get_and_delete_are_not_offered(server):
    for method in ("GET", "DELETE"):
        request = urllib.request.Request(server.url + "/mcp/a", method=method)
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(request)
        assert e.value.code == 405
