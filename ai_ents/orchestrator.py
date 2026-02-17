"""Multi-agent orchestrator for ai-ents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ai_ents.agent import Agent, AgentResult


@dataclass
class OrchestratorResult:
    """Collected results from an orchestrated multi-agent run."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    final_output: str = ""

    def __str__(self) -> str:
        return self.final_output


class Orchestrator:
    """Coordinates multiple agents in a sequential pipeline.

    Each agent in the pipeline receives the output of the previous agent
    as additional context, allowing complex tasks to be decomposed into
    specialised sub-tasks.

    Example::

        orchestrator = Orchestrator()
        orchestrator.add_agent(researcher, prompt="Research quantum computing")
        orchestrator.add_agent(writer, prompt="Write a summary based on the research")
        result = orchestrator.run()
        print(result.final_output)
    """

    def __init__(self) -> None:
        self._pipeline: list[dict[str, Any]] = []

    def add_agent(
        self,
        agent: Agent,
        prompt: str,
        context_key: str = "previous_output",
    ) -> "Orchestrator":
        """Append an agent step to the pipeline.

        Args:
            agent: The Agent to run at this step.
            prompt: The task prompt for this agent.
            context_key: Key used to pass the prior step's output as context.

        Returns:
            self — allows method chaining.
        """
        self._pipeline.append(
            {"agent": agent, "prompt": prompt, "context_key": context_key}
        )
        return self

    def run(self, initial_context: dict[str, Any] | None = None) -> OrchestratorResult:
        """Execute the pipeline sequentially.

        Args:
            initial_context: Optional key/value pairs passed to the first agent.

        Returns:
            OrchestratorResult containing each step's AgentResult and the final output.
        """
        if not self._pipeline:
            return OrchestratorResult(final_output="No agents in pipeline.")

        result = OrchestratorResult()
        context: dict[str, Any] = dict(initial_context or {})
        last_output = ""

        for step in self._pipeline:
            agent: Agent = step["agent"]
            prompt: str = step["prompt"]
            ctx_key: str = step["context_key"]

            if last_output:
                context[ctx_key] = last_output

            agent_result: AgentResult = agent.run(prompt, context=context or None)
            last_output = agent_result.output

            result.steps.append(
                {
                    "agent": agent.name,
                    "prompt": prompt,
                    "result": agent_result,
                }
            )

        result.final_output = last_output
        return result

    def __repr__(self) -> str:
        names = [s["agent"].name for s in self._pipeline]
        return f"Orchestrator(pipeline={names})"
