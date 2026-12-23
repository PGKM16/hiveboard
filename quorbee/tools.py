"""Framework-neutral agent tools for a Board.

Use them in one of three ways:

* With a model API directly: tools.schemas(provider) gives the tool definitions, and
  tools.handle(response, provider) runs the tools the model called and returns the messages
  that answer it. provider is "openai" (also every OpenAI-compatible API), "openai_responses",
  "anthropic", "gemini" or "bedrock"; see providers.py.
* AgentTools(board, "agent-1").functions(): plain Python callables with type hints and
  docstrings, for frameworks that wrap functions (LangChain, OpenAI Agents SDK, Google ADK, ...).
* TOOL_SPECS: the schemas in a neutral {name, description, parameters} form, and
  tools.call(name, arguments) to run one tool by name.

Worker agents get AgentTools. A separate reviewing agent gets AuditorTools, which can read
the board's history and decisions but change nothing. Workers have no access to the history:
it records who proposed and rated what, and seeing that would bias their own judgement.

Every tool returns a JSON-serialisable dict. Invalid moves come back as {"error": ...}
instead of raising, so the model sees what went wrong and can correct itself.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable, Optional, Union

from . import providers
from .board import REPORT_WITH, Board, BoardError

TOOL_SPECS: list[dict] = [
    {
        "name": "claim_next",
        "description": "Take the most pressing open task for you from the shared board. "
        "Returns {'task': null} when nothing needs you right now. The task's 'kind' says what to do: "
        "'work' -> do it, then complete_task; 'explore' -> work out your own solution in full in your reply, "
        "then submit_candidate; 'inspect' -> check the proposal step by step in your reply, then "
        "assess_candidate.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "post_task",
        "description": "Add a task to the shared board, e.g. a subtask you found. Set decision=true when "
        "several solutions are possible and the swarm should choose one (honeybee-style: explore, "
        "advertise, inspect, quorum).",
        "parameters": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "description": "Task type, e.g. 'code', 'research', 'test'."},
                "description": {"type": "string"},
                "priority": {"type": "number", "description": "Starting urgency, default 1.0."},
                "depends_on": {"type": "array", "items": {"type": "string"}, "description": "Task ids."},
                "decision": {"type": "boolean"},
            },
            "required": ["type", "description"],
        },
    },
    {
        "name": "complete_task",
        "description": "Only for tasks whose kind is 'work' ('explore' ends with submit_candidate, 'inspect' with "
        "assess_candidate): report that the work is finished. Set success=false if you could not do it; the "
        "task then goes back on the board.",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "success": {"type": "boolean"},
                "result": {"type": "string", "description": "Your output; later tasks receive it."},
            },
            "required": ["task_id", "success"],
        },
    },
    {
        "name": "release_task",
        "description": "Give a claimed task back without finishing it, e.g. when it is outside your skills.",
        "parameters": {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        },
    },
    {
        "name": "submit_candidate",
        "description": "Report your own solution for an 'explore' task. key is a short canonical form of "
        "its outcome (e.g. the final answer) so identical outcomes from different agents count as the "
        "same option; use null if you found nothing usable. If the answer says 'rejected', you still have the task: fix the "
        "problem and submit again. quality (0 to 1) is your honest estimate.",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "content": {"type": "string", "description": "your complete solution, including the working"},
                "key": {"type": ["string", "null"]},
                "quality": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["task_id", "content", "key", "quality"],
        },
    },
    {
        "name": "assess_candidate",
        "description": "Rate the proposal in an 'inspect' task after checking it yourself: quality from "
        "0 (certainly wrong) to 1 (certainly right).",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "quality": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["task_id", "quality"],
        },
    },
]


AUDITOR_TOOL_SPECS: list[dict] = [
    {
        "name": "read_history",
        "description": "Read the board's history: who posted, claimed, completed, proposed, assessed or decided "
        "what, oldest first. Pass since=<last seq you saw> to get only newer events, and task_id to follow one task.",
        "parameters": {
            "type": "object",
            "properties": {
                "since": {"type": "integer", "description": "Only events with a higher seq. Default 0."},
                "task_id": {"type": "string"},
                "limit": {"type": "integer", "description": "Maximum events, default 100."},
            },
            "required": [],
        },
    },
    {
        "name": "get_decision",
        "description": "State of a decision task: its winner, if decided, and every option with its support.",
        "parameters": {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        },
    },
]


def tool_schemas(provider: str, specs: Optional[list[dict]] = None) -> list[dict]:
    """Tool definitions in the format of `provider` (worker tools by default); see providers.PROVIDERS."""
    return providers.to_schemas(specs or TOOL_SPECS, provider)


def openai_tools(specs: Optional[list[dict]] = None) -> list[dict]:
    """Tool schemas in the OpenAI Chat Completions format, used by most OpenAI-compatible APIs."""
    return tool_schemas("openai", specs)


def anthropic_tools(specs: Optional[list[dict]] = None) -> list[dict]:
    """Tool schemas in the Anthropic Messages API format."""
    return tool_schemas("anthropic", specs)


def gemini_tools(specs: Optional[list[dict]] = None) -> list[dict]:
    """Tool schemas in the Gemini API format (google-genai and Vertex AI)."""
    return tool_schemas("gemini", specs)


# A backslash with the escape it starts. \b and \f are left out: nobody means a backspace or a form
# feed, so in text that is already broken they are the start of a path or a formula.
_ESCAPE = re.compile(r'\\(["\\/nrt]|u[0-9a-fA-F]{4})?')


def parse_arguments(text: str) -> Any:
    """Read a tool call's JSON arguments, tolerating text that was not escaped properly.

    Valid JSON is read as it is. Only if that fails are raw line breaks inside strings accepted
    and stray backslashes (code, formulas, file paths) taken literally. Anything else, such as
    a call that was cut off, still raises json.JSONDecodeError: quorbee does not guess.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = _ESCAPE.sub(lambda m: m.group() if m.group(1) else "\\\\", text)
        try:
            return json.loads(repaired, strict=False)
        except json.JSONDecodeError:
            pass
        raise  # the original error, whose positions match what the model wrote


class _ToolSet:
    """What worker and auditor tools share: schemas, dispatch by name, and model-response handling."""

    specs: list[dict] = []

    def functions(self) -> list[Callable[..., dict]]:
        return [getattr(self, spec["name"]) for spec in self.specs]

    def schemas(self, provider: str = "openai") -> list[dict]:
        """Definitions of these tools in the format of `provider`."""
        return providers.to_schemas(self.specs, provider)

    def call(self, name: str, arguments: Union[dict, str, None] = None) -> dict:
        """Run a tool by name; arguments may be a dict or a JSON string as most APIs return it."""
        if name not in {s["name"] for s in self.specs}:
            return {"error": f"unknown tool {name}"}
        try:
            args: Any = parse_arguments(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        except json.JSONDecodeError as e:
            return {"error": f"arguments are not valid JSON: {e}"}
        try:
            return getattr(self, name)(**args)
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}"}

    def handle(self, response: Any, provider: str = "openai") -> list[dict]:
        """Run every tool the model called in `response` and return the messages that answer it.

        Append the model's own turn to the conversation first, then these messages. An empty
        list means the model called no tool. Works with SDK response objects and plain dicts.
        """
        return providers.handle(response, provider, self.call)


class AgentTools(_ToolSet):
    """The board as seen by one agent."""

    specs = TOOL_SPECS

    def __init__(self, board: Board, agent_id: str, types: Optional[Iterable[str]] = None):
        self.board = board
        self.agent_id = agent_id
        self.types = list(types) if types is not None else None

    def schemas(self, provider: str = "openai", task: Optional[dict] = None) -> list[dict]:
        """Definitions of these tools in the format of `provider`. With `task`, as claim_next returned
        it, only those that make sense while working on it: no claim_next, and no tool that reports
        on another kind of task."""
        if task is None:
            return super().schemas(provider)
        unfit = {"claim_next", *REPORT_WITH.values()} - {REPORT_WITH[task["kind"]]}
        return providers.to_schemas([s for s in self.specs if s["name"] not in unfit], provider)

    def has_task(self) -> bool:
        """True while this agent holds a task it has not reported on. For the code that runs the
        agent, not a tool for the model: see "Run agents without idle calls" in the README."""
        return self.board.has_task(self.agent_id)

    def claim_next(self) -> dict:
        """Take the most pressing open task for you from the shared board."""
        return self._safe(lambda: {"task": self.board.claim_next(self.agent_id, self.types)})

    def post_task(
        self,
        type: str,
        description: str,
        priority: float = 1.0,
        depends_on: Optional[list[str]] = None,
        decision: bool = False,
    ) -> dict:
        """Add a task to the shared board. decision=True lets the swarm choose among options."""
        return self._safe(
            lambda: {
                "task_id": self.board.post_task(type, description, priority, depends_on or [], decision, self.agent_id)
            }
        )

    def complete_task(self, task_id: str, success: bool, result: str = "") -> dict:
        """Finish a work task you claimed; success=False puts it back on the board."""
        return self._safe(lambda: self.board.complete_task(self.agent_id, task_id, success, result))

    def release_task(self, task_id: str) -> dict:
        """Give a claimed task back without finishing it."""
        return self._safe(lambda: self.board.release_task(self.agent_id, task_id))

    def submit_candidate(self, task_id: str, content: str, key: Optional[str], quality: float) -> dict:
        """Report your own solution for an explore task: outcome key and quality 0..1."""
        return self._safe(lambda: self.board.submit_candidate(self.agent_id, task_id, content, key, quality))

    def assess_candidate(self, task_id: str, quality: float) -> dict:
        """Rate a proposal you inspected, from 0 (certainly wrong) to 1 (certainly right)."""
        return self._safe(lambda: self.board.assess_candidate(self.agent_id, task_id, quality))

    @staticmethod
    def _safe(fn: Callable[[], dict]) -> dict:
        try:
            return fn()
        except (BoardError, KeyError) as e:
            return {"error": str(e)}


class AuditorTools(_ToolSet):
    """Read-only view of the board for a reviewing agent."""

    specs = AUDITOR_TOOL_SPECS

    def __init__(self, board: Board):
        self.board = board

    def read_history(self, since: int = 0, task_id: Optional[str] = None, limit: int = 100) -> dict:
        """Read the board's history (oldest first); since=<last seq seen> returns only newer events."""
        return AgentTools._safe(lambda: {"events": self.board.history(since, task_id, limit)})

    def get_decision(self, task_id: str) -> dict:
        """Winner and every option of a decision task."""
        return AgentTools._safe(lambda: self.board.get_decision(task_id))
