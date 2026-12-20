"""hiveboard: insect-inspired coordination for LLM agent swarms."""

from .board import Board, BoardError, Config, Task
from .nest import NestSiteDecision, Site
from .tools import AUDITOR_TOOL_SPECS, TOOL_SPECS, AgentTools, AuditorTools, anthropic_tools, openai_tools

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
    "openai_tools",
    "anthropic_tools",
]
__version__ = "0.6.0"
