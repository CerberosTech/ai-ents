"""ai-ents: A lightweight framework for building and orchestrating AI agents with Claude."""

from ai_ents.agent import Agent, AgentResult
from ai_ents.tools import Tool, tool
from ai_ents.orchestrator import Orchestrator

__all__ = ["Agent", "AgentResult", "Tool", "tool", "Orchestrator"]
__version__ = "0.1.0"
