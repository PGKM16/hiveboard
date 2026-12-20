"""hiveboard: insect-inspired coordination for LLM agent swarms."""

from .board import Board, BoardError, Config, Task
from .nest import NestSiteDecision, Site
from .providers import PROVIDERS
from .tools import (
    AUDITOR_TOOL_SPECS,
    TOOL_SPECS,
    AgentTools,
    AuditorTools,
    anthropic_tools,
    gemini_tools,
    openai_tools,
    tool_schemas,
)

__all__ = [
    "Board",
    "BoardError",
    "NestSiteDecision",
    "Site",
    "Config",
    "Task",
    "AgentTools",
    "AuditorTools",
    "AUDITOR_TOOL_SPECS",
    "TOOL_SPECS",
    "PROVIDERS",
    "tool_schemas",
    "openai_tools",
    "anthropic_tools",
    "gemini_tools",
]
__version__ = "0.8.0"
