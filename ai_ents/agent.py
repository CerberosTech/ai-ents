"""Core Agent class for ai-ents."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import anthropic

from ai_ents.tools import Tool, execute_tool


@dataclass
class AgentResult:
    """The outcome of a single agent run."""

    output: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""

    def __str__(self) -> str:
        return self.output


class Agent:
    """A Claude-powered agent that can use tools to complete tasks.

    Args:
        name: Human-readable name for this agent.
        system: System prompt defining the agent's role and behaviour.
        tools: List of Tool objects the agent may call.
        model: Claude model ID to use.
        max_iterations: Maximum tool-call loops before giving up.
        client: Optional pre-configured Anthropic client.

    Example::

        from ai_ents import Agent, tool

        @tool("Returns the square of a number")
        def square(n: int) -> int:
            return n * n

        agent = Agent(
            name="math",
            system="You are a helpful math assistant.",
            tools=[square],
        )
        result = agent.run("What is the square of 7?")
        print(result)
    """

    DEFAULT_MODEL = "claude-opus-4-6"

    def __init__(
        self,
        name: str,
        system: str,
        tools: list[Tool] | None = None,
        model: str = DEFAULT_MODEL,
        max_iterations: int = 10,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.name = name
        self.system = system
        self.tools = tools or []
        self.model = model
        self.max_iterations = max_iterations
        self._client = client or anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", "")
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, prompt: str, context: dict[str, Any] | None = None) -> AgentResult:
        """Run the agent synchronously on *prompt* and return an AgentResult."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        if context:
            ctx_text = "\n".join(f"{k}: {v}" for k, v in context.items())
            messages[0]["content"] = f"Context:\n{ctx_text}\n\n{prompt}"

        tool_calls_log: list[dict[str, Any]] = []
        total_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}

        api_tools = [t.to_api_schema() for t in self.tools] if self.tools else []

        for _ in range(self.max_iterations):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "max_tokens": 4096,
                "system": self.system,
                "messages": messages,
            }
            if api_tools:
                kwargs["tools"] = api_tools

            response = self._client.messages.create(**kwargs)

            # Accumulate token usage
            if hasattr(response, "usage"):
                total_usage["input_tokens"] += response.usage.input_tokens
                total_usage["output_tokens"] += response.usage.output_tokens

            # Check stop reason
            if response.stop_reason == "end_turn":
                text = self._extract_text(response)
                return AgentResult(
                    output=text,
                    tool_calls=tool_calls_log,
                    usage=total_usage,
                    model=self.model,
                )

            if response.stop_reason == "tool_use":
                # Add assistant message and process all tool calls
                messages.append({"role": "assistant", "content": response.content})
                tool_results = []

                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    result_str = execute_tool(self.tools, block.name, block.input)
                    tool_calls_log.append(
                        {"tool": block.name, "input": block.input, "result": result_str}
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result_str,
                        }
                    )

                messages.append({"role": "user", "content": tool_results})
                continue

            # Unexpected stop reason — return whatever text we have
            break

        text = self._extract_text(response)  # type: ignore[possibly-undefined]
        return AgentResult(
            output=text or "Agent reached max iterations without a final answer.",
            tool_calls=tool_calls_log,
            usage=total_usage,
            model=self.model,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(response: Any) -> str:
        parts = [b.text for b in response.content if hasattr(b, "text")]
        return "\n".join(parts).strip()

    def __repr__(self) -> str:
        return f"Agent(name={self.name!r}, model={self.model!r}, tools={len(self.tools)})"
