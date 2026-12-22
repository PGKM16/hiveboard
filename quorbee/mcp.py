"""MCP server: one shared board for a whole swarm, over HTTP, with no dependencies.

Any MCP client (Claude Code, Codex, Cursor, Gemini CLI, VS Code, the OpenAI Agents SDK, ...)
can join a swarm without integration code. Run it:

    python -m quorbee.mcp --port 8765
    (or: quorbee-mcp --port 8765)

and point each agent at its own address:

    http://127.0.0.1:8765/mcp/<agent_id>              worker tools for that agent
    http://127.0.0.1:8765/mcp/<agent_id>?types=a,b    ... restricted to these task types
    http://127.0.0.1:8765/audit                        read-only reviewer tools

The reviewer endpoint needs the audit token printed at start-up, sent as
"Authorization: Bearer <token>". Workers never get it: the history records who proposed and
rated what, and seeing that would bias their own judgement. With --token, worker endpoints
need a token as well, so only agents you set up can join.

The board is kept in a file (quorbee.db by default, --board to choose, --memory for
none), so a restarted server carries on where it stopped. Tasks held by an agent that
stops answering go back on the board after --claim-timeout seconds (30 minutes by default).

The transport is MCP's Streamable HTTP. The server is stateless: every POST carries one
JSON-RPC message (or a batch) and gets a JSON reply, so it needs no sessions and no
event streams. Swarm settings (quorum, scouts, ...) are fixed by whoever starts the server.

Clients that only start local servers as a subprocess (such as Claude Desktop) use the bridge,
which passes MCP messages between its stdin/stdout and the server:

    quorbee-mcp bridge http://127.0.0.1:8765/mcp/<agent_id>
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, BinaryIO, Optional
from urllib.parse import parse_qs, urlsplit

from .board import Board, Config
from .store import StoreError
from .tools import AgentTools, AuditorTools, _ToolSet

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
_AGENT_ID = re.compile(r"[A-Za-z0-9_.@-]{1,64}")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}

WORKER_INSTRUCTIONS = (
    "You are one agent in a swarm that shares a task board; the other agents are not reachable directly. "
    "Call claim_next to get the most pressing task for you. Its 'kind' says what to do: "
    "'work' -> do it, then complete_task with your result; "
    "'explore' -> work out your own solution in full in your reply, then submit_candidate with the complete "
    "solution, a short canonical key for its outcome and an honest quality from 0 to 1; "
    "'inspect' -> check the given proposal step by step in your reply, then assess_candidate. "
    "Post subtasks you discover with post_task. When claim_next returns no task, nothing needs you right now."
)
AUDITOR_INSTRUCTIONS = (
    "Read-only view of a swarm's shared task board for review: read_history shows who posted, claimed, "
    "completed, proposed, assessed or decided what; get_decision shows a decision's winner and options."
)


def _version() -> str:
    from . import __version__

    return __version__


class _Rpc(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _dispatch(tools: _ToolSet, instructions: str, message: Any) -> Optional[dict]:
    """Answer one JSON-RPC message; None for notifications and client responses."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid JSON-RPC message"}}
    if "method" not in message:  # a response from the client; this server never asks anything
        return None
    is_request = "id" in message
    try:
        result = _method(tools, instructions, message["method"], message.get("params") or {})
    except _Rpc as e:
        return {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": e.code, "message": str(e)}} if is_request else None
    return {"jsonrpc": "2.0", "id": message["id"], "result": result} if is_request else None


def _method(tools: _ToolSet, instructions: str, method: str, params: dict) -> dict:
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "quorbee", "version": _version()},
            "instructions": instructions,
        }
    if method == "ping" or method.startswith("notifications/"):
        return {}
    if method == "tools/list":
        return {
            "tools": [
                {"name": s["name"], "description": s["description"], "inputSchema": s["parameters"]} for s in tools.specs
            ]
        }
    if method == "tools/call":
        name = params.get("name")
        if name not in {s["name"] for s in tools.specs}:
            raise _Rpc(-32602, f"unknown tool {name}")
        result = tools.call(name, params.get("arguments") or {})
        return {
            "content": [{"type": "text", "text": json.dumps(result)}],
            "structuredContent": result,
            "isError": "error" in result,
        }
    raise _Rpc(-32601, f"method not found: {method}")


def _same(given: str, expected: str) -> bool:
    return hmac.compare_digest(given.encode("utf-8", "replace"), expected.encode("utf-8"))


class MCPServer:
    """Serves `board` to MCP clients. Use start() for a background thread or serve_forever()."""

    def __init__(
        self,
        board: Board,
        host: str = "127.0.0.1",
        port: int = 8765,
        token: Optional[str] = None,
        audit_token: Optional[str] = None,
        allowed_origins: tuple[str, ...] = (),
    ):
        self.board = board
        self.token = token
        self.audit_token = audit_token or secrets.token_urlsafe(24)
        self.allowed_origins = set(allowed_origins)
        self._auditor = AuditorTools(board)
        self._agents: dict[tuple[str, Optional[tuple[str, ...]]], AgentTools] = {}
        self._agents_lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), self._handler())
        self.httpd.daemon_threads = True
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "MCPServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _worker(self, agent_id: str, types: Optional[tuple[str, ...]]) -> AgentTools:
        with self._agents_lock:
            key = (agent_id, types)
            if key not in self._agents:
                self._agents[key] = AgentTools(self.board, agent_id, types)
            return self._agents[key]

    def _origin_ok(self, origin: Optional[str]) -> bool:
        """Guard against DNS rebinding: browsers may only call from local pages or allowed origins."""
        if not origin:
            return True
        if origin in self.allowed_origins:
            return True
        host = urlsplit(origin).hostname or ""
        return host in _LOCAL_HOSTS or f"[{host}]" in _LOCAL_HOSTS

    def _handler(self) -> type:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # quiet by default
                pass

            def _send(self, status: int, body: Any = None) -> None:
                data = b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                if body is not None:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):  # the client hung up; nothing to answer
                    pass

            def _route(self) -> Optional[tuple[_ToolSet, str]]:
                """The tool set this request may use, or None after sending an error."""
                if not server._origin_ok(self.headers.get("Origin")):
                    self._send(403, {"error": "origin not allowed"})
                    return None
                parts = urlsplit(self.path)
                given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
                if parts.path.rstrip("/") == "/audit":
                    if not _same(given, server.audit_token):
                        self._send(401, {"error": "the audit endpoint needs the audit token"})
                        return None
                    return server._auditor, AUDITOR_INSTRUCTIONS
                match = re.fullmatch(r"/mcp/([^/]+)/?", parts.path)
                if not match or not _AGENT_ID.fullmatch(match.group(1)):
                    self._send(404, {"error": "use /mcp/<agent_id> (letters, digits, _ . @ -) or /audit"})
                    return None
                if server.token is not None and not _same(given, server.token):
                    self._send(401, {"error": "this board needs a token"})
                    return None
                types = parse_qs(parts.query).get("types")
                types = tuple(t for t in ",".join(types).split(",") if t) if types else None
                return server._worker(match.group(1), types), WORKER_INSTRUCTIONS

            def do_POST(self) -> None:
                route = self._route()
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                if route is None:
                    return
                tools, instructions = route
                try:
                    message = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                    return
                if isinstance(message, list):  # batches, as allowed by protocol 2025-03-26
                    replies = [r for r in (_dispatch(tools, instructions, m) for m in message) if r is not None]
                    self._send(200, replies) if replies else self._send(202)
                else:
                    reply = _dispatch(tools, instructions, message)
                    self._send(200, reply) if reply is not None else self._send(202)

            def do_GET(self) -> None:  # no server-initiated event stream
                if self._route() is not None:
                    self._send(405, {"error": "this server does not open event streams; use POST"})

            def do_DELETE(self) -> None:  # stateless: there is no session to end
                if self._route() is not None:
                    self._send(405, {"error": "this server has no sessions"})

        return Handler


def bridge(url: str, token: Optional[str] = None, stdin: Optional[BinaryIO] = None, stdout: Optional[BinaryIO] = None) -> None:
    """Pass MCP messages between stdio (one JSON message per line) and the server at `url`."""
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    local = (urlsplit(url).hostname or "") in {"localhost", "127.0.0.1", "::1"}
    opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if local else []))

    def reply(message: Any, error: str) -> None:
        if isinstance(message, dict) and "id" in message and "method" in message:  # requests need an answer
            out = {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32000, "message": error}}
            stdout.write(json.dumps(out).encode() + b"\n")
            stdout.flush()

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            message = None
        try:
            with opener.open(urllib.request.Request(url, data=line, headers=headers, method="POST"), timeout=600) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            body = e.read()
            if not body.startswith(b"{\"jsonrpc\""):  # an HTTP-level refusal (token, address), not an MCP answer
                reply(message, f"quorbee server answered HTTP {e.code}: {body.decode(errors='replace')[:200]}")
                continue
        except (urllib.error.URLError, OSError) as e:
            reply(message, f"cannot reach the quorbee server at {url}: {e}")
            continue
        if body:
            stdout.write(body.strip() + b"\n")
            stdout.flush()


def bridge_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="quorbee-mcp bridge",
        description="Connect a stdio-only MCP client (such as Claude Desktop) to a running quorbee MCP server.",
    )
    parser.add_argument("url", help="the agent's address, e.g. http://127.0.0.1:8765/mcp/desktop-1")
    parser.add_argument("--token", help="bearer token, if the server needs one (default: $QUORBEE_TOKEN)")
    args = parser.parse_args(argv)
    try:
        bridge(args.url, args.token or os.environ.get("QUORBEE_TOKEN"))
    except KeyboardInterrupt:
        pass


def main(argv: Optional[list[str]] = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["bridge"]:
        return bridge_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="quorbee-mcp",
        description="Serve one shared quorbee to MCP clients. 'quorbee-mcp bridge URL' connects stdio-only clients.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--board", default="quorbee.db", help="file that keeps the board (default: quorbee.db)")
    parser.add_argument("--memory", action="store_true", help="keep the board in memory only; it is lost on exit")
    parser.add_argument("--token", help="require this bearer token on worker endpoints")
    parser.add_argument("--audit-token", help="bearer token for /audit (default: a random one, printed at start-up)")
    parser.add_argument("--allow-origin", action="append", default=[], help="extra browser origin to accept")
    parser.add_argument("--quorum", type=float, help=f"default {Config.quorum}; between 0 and 1 = share of scouts")
    parser.add_argument("--scouts", type=int, help="agents that may take part in a decision (default: all)")
    parser.add_argument("--max-trips", type=int, help="explorations, inspections and rejected proposals before an open decision ends undecided (default: no limit)")
    parser.add_argument("--accept-quality", type=float, help=f"minimum rating to dance (default {Config.accept_quality})")
    parser.add_argument(
        "--claim-timeout", type=float, default=1800,
        help="seconds after which a task held by a silent agent goes back on the board (default 1800; 0 = never)",
    )
    args = parser.parse_args(argv)

    settings = {"quorum": args.quorum, "scouts": args.scouts, "max_trips": args.max_trips, "accept_quality": args.accept_quality}
    config = Config(**{k: v for k, v in settings.items() if v is not None}, claim_timeout=args.claim_timeout or None)
    if args.memory:
        board = Board(config)
    else:
        try:
            board = Board.open(args.board, config)
        except StoreError as e:
            parser.exit(1, f"quorbee-mcp: {e}\n")
    server = MCPServer(board, args.host, args.port, args.token, args.audit_token, tuple(args.allow_origin))
    print(f"quorbee MCP server on {server.url}", file=sys.stderr)
    where = "in memory only (lost on exit)" if args.memory else f"kept in {os.path.abspath(args.board)}"
    print(f"  board:    {where}, {len(board.snapshot())} tasks", file=sys.stderr)
    print(f"  workers:  {server.url}/mcp/<agent_id>", file=sys.stderr)
    print(f"  reviewer: {server.url}/audit  (Authorization: Bearer {server.audit_token})", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()
        board.close()


if __name__ == "__main__":
    main()
