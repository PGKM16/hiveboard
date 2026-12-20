"""Tool schemas and tool-call handling for each model API, without importing any SDK.

Almost every current model is reached through one of five API formats:

* "openai": OpenAI Chat Completions, and every OpenAI-compatible API: DeepSeek, Mistral, xAI Grok,
  Qwen (DashScope), Groq, Together, Fireworks, OpenRouter, Ollama, vLLM, SGLang, LM Studio, and the
  OpenAI-compatible endpoints of Gemini and Claude.
* "openai_responses": the OpenAI Responses API.
* "anthropic": the Anthropic Messages API (Claude, also on Bedrock and Vertex AI through the Anthropic SDK).
* "gemini": the Gemini API and Vertex AI through google-genai (Gemini, Gemma).
* "bedrock": the Amazon Bedrock Converse API (every tool-capable model on Bedrock).

Responses are read by key or attribute, so SDK objects and plain dicts (raw HTTP) both work.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Callable, NamedTuple, Optional

PROVIDERS = ("openai", "openai_responses", "anthropic", "gemini", "bedrock")


class ToolCall(NamedTuple):
    id: Optional[str]
    name: str
    arguments: Any  # dict, JSON string or None


def _check(provider: str) -> None:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; use one of {', '.join(PROVIDERS)}")


def _get(obj: Any, *names: str) -> Any:
    """First non-None field among `names`, read as a key or an attribute."""
    for name in names:
        value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


# ---------------------------------------------------------------- schemas


_GEMINI_KEYS = {"type", "description", "properties", "required", "items", "enum", "minimum", "maximum", "nullable"}


def _gemini_schema(schema: dict) -> dict:
    """JSON Schema -> the OpenAPI subset Gemini accepts: no type lists, no empty `properties`."""
    out = {k: v for k, v in schema.items() if k in _GEMINI_KEYS}
    if isinstance(out.get("type"), list):
        types = [t for t in out["type"] if t != "null"]
        out["type"] = types[0]
        if len(types) < len(schema["type"]):
            out["nullable"] = True
    if out.get("properties"):
        out["properties"] = {k: _gemini_schema(v) for k, v in out["properties"].items()}
    else:
        out.pop("properties", None)
    if not out.get("required"):
        out.pop("required", None)
    if "items" in out:
        out["items"] = _gemini_schema(out["items"])
    return out


def to_schemas(specs: list[dict], provider: str) -> list[dict]:
    """Neutral {name, description, parameters} specs in the tool format of `provider`."""
    _check(provider)
    if provider == "openai":
        return [{"type": "function", "function": dict(s)} for s in specs]
    if provider == "openai_responses":
        return [{"type": "function", **s} for s in specs]
    if provider == "anthropic":
        return [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]} for s in specs]
    if provider == "bedrock":
        return [
            {"toolSpec": {"name": s["name"], "description": s["description"], "inputSchema": {"json": s["parameters"]}}}
            for s in specs
        ]
    declarations = []
    for s in specs:
        declaration = {"name": s["name"], "description": s["description"]}
        if s["parameters"].get("properties"):  # Gemini rejects an object without properties
            declaration["parameters"] = _gemini_schema(s["parameters"])
        declarations.append(declaration)
    return [{"function_declarations": declarations}]


# ---------------------------------------------------------------- reading tool calls


def extract_calls(response: Any, provider: str) -> list[ToolCall]:
    """The tool calls in a model response (or in its message / content list)."""
    _check(provider)
    if provider == "openai":
        choices = _get(response, "choices")
        message = _get(choices[0], "message") if choices else response
        return [
            ToolCall(_get(c, "id"), _get(_get(c, "function"), "name"), _get(_get(c, "function"), "arguments"))
            for c in _get(message, "tool_calls") or []
        ]
    if provider == "openai_responses":
        items = response if isinstance(response, list) else _get(response, "output") or []
        return [
            ToolCall(_get(i, "call_id"), _get(i, "name"), _get(i, "arguments"))
            for i in items
            if _get(i, "type") == "function_call"
        ]
    if provider == "anthropic":
        blocks = response if isinstance(response, list) else _get(response, "content") or []
        return [ToolCall(_get(b, "id"), _get(b, "name"), _get(b, "input")) for b in blocks if _get(b, "type") == "tool_use"]
    if provider == "bedrock":
        message = _get(_get(response, "output"), "message") if _get(response, "output") else response
        blocks = message if isinstance(message, list) else _get(message, "content") or []
        uses = [_get(b, "toolUse") for b in blocks]
        return [ToolCall(_get(u, "toolUseId"), _get(u, "name"), _get(u, "input")) for u in uses if u is not None]
    # gemini: a response, a candidate's content, or a list of parts
    if isinstance(response, list):
        parts = response
    else:
        candidates = _get(response, "candidates")
        content = _get(candidates[0], "content") if candidates else response
        parts = _get(content, "parts") or []
    calls = [_get(p, "function_call", "functionCall") for p in parts]
    return [ToolCall(_get(c, "id"), _get(c, "name"), _get(c, "args")) for c in calls if c is not None]


# ---------------------------------------------------------------- answering tool calls


def result_messages(results: list[tuple[ToolCall, dict]], provider: str) -> list[dict]:
    """The messages (or input items) that return `results` to the model, ready to append to the conversation."""
    _check(provider)
    if not results:
        return []
    if provider == "openai":
        return [{"role": "tool", "tool_call_id": c.id, "content": json.dumps(r)} for c, r in results]
    if provider == "openai_responses":
        return [{"type": "function_call_output", "call_id": c.id, "output": json.dumps(r)} for c, r in results]
    if provider == "anthropic":
        blocks = []
        for c, r in results:
            block = {"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(r)}
            if "error" in r:
                block["is_error"] = True
            blocks.append(block)
        return [{"role": "user", "content": blocks}]
    if provider == "bedrock":
        blocks = []
        for c, r in results:
            block = {"toolUseId": c.id, "content": [{"json": r}]}
            if "error" in r:
                block["status"] = "error"
            blocks.append({"toolResult": block})
        return [{"role": "user", "content": blocks}]
    parts = []
    for c, r in results:
        response = {"name": c.name, "response": r}
        if c.id:
            response["id"] = c.id
        parts.append({"function_response": response})
    return [{"role": "user", "parts": parts}]


def handle(response: Any, provider: str, call: Callable[[str, Any], dict]) -> list[dict]:
    """Run every tool call in `response` with `call(name, arguments)` and return the reply messages.

    An empty list means the model called no tool.
    """
    return result_messages([(c, call(c.name, c.arguments)) for c in extract_calls(response, provider)], provider)
