"""Tests for the Agent and Orchestrator classes (using mocks — no API calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ai_ents.agent import Agent, AgentResult
from ai_ents.orchestrator import Orchestrator
from ai_ents.tools import tool


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_text_response(text: str, stop_reason: str = "end_turn") -> MagicMock:
    """Build a fake Anthropic Messages API response with a text block."""
    block = SimpleNamespace(type="text", text=text)
    response = MagicMock()
    response.stop_reason = stop_reason
    response.content = [block]
    response.usage = SimpleNamespace(input_tokens=10, output_tokens=20)
    return response


def _make_tool_use_response(
    tool_name: str, tool_id: str, inputs: dict[str, Any]
) -> MagicMock:
    """Build a fake response that requests a tool call."""
    block = SimpleNamespace(type="tool_use", name=tool_name, id=tool_id, input=inputs)
    response = MagicMock()
    response.stop_reason = "tool_use"
    response.content = [block]
    response.usage = SimpleNamespace(input_tokens=10, output_tokens=15)
    return response


@tool("Returns a fixed greeting")
def greeter(name: str) -> str:
    return f"Hello, {name}!"


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------


class TestAgent:
    def test_repr(self):
        agent = Agent(name="test", system="You are a test agent.", tools=[greeter])
        assert "test" in repr(agent)
        assert "1" in repr(agent)

    def test_run_end_turn(self):
        agent = Agent(name="basic", system="Be helpful.")
        mock_response = _make_text_response("The answer is 42.")

        with patch.object(agent._client.messages, "create", return_value=mock_response):
            result = agent.run("What is the answer?")

        assert isinstance(result, AgentResult)
        assert "42" in result.output
        assert result.tool_calls == []
        assert result.usage["input_tokens"] == 10
        assert result.usage["output_tokens"] == 20

    def test_run_with_tool_call(self):
        agent = Agent(name="tooled", system="Use tools.", tools=[greeter])

        tool_response = _make_tool_use_response("greeter", "call_1", {"name": "World"})
        final_response = _make_text_response("The greeter said: Hello, World!")

        with patch.object(
            agent._client.messages,
            "create",
            side_effect=[tool_response, final_response],
        ):
            result = agent.run("Say hello to the world.")

        assert "Hello, World!" in result.output
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["tool"] == "greeter"
        assert result.tool_calls[0]["result"] == "Hello, World!"

    def test_run_with_context(self):
        agent = Agent(name="ctx-agent", system="Answer with context.")
        mock_response = _make_text_response("I used the context.")
        captured: list[dict[str, Any]] = []

        def capture_call(**kwargs: Any) -> MagicMock:
            captured.append(kwargs)
            return mock_response

        with patch.object(agent._client.messages, "create", side_effect=capture_call):
            agent.run("Summarise", context={"topic": "quantum computing"})

        prompt_sent = captured[0]["messages"][0]["content"]
        assert "quantum computing" in prompt_sent

    def test_str_result(self):
        result = AgentResult(output="hello world")
        assert str(result) == "hello world"


# ---------------------------------------------------------------------------
# Orchestrator tests
# ---------------------------------------------------------------------------


class TestOrchestrator:
    def _make_agent(self, name: str, response_text: str) -> Agent:
        agent = Agent(name=name, system="Test agent.")
        mock_response = _make_text_response(response_text)
        agent._client.messages.create = MagicMock(return_value=mock_response)
        return agent

    def test_empty_pipeline(self):
        result = Orchestrator().run()
        assert "No agents" in result.final_output

    def test_single_agent_pipeline(self):
        agent = self._make_agent("solo", "Done!")
        result = Orchestrator().add_agent(agent, "Do the thing").run()
        assert result.final_output == "Done!"
        assert len(result.steps) == 1

    def test_multi_agent_pipeline_passes_output(self):
        a1 = self._make_agent("first", "Research complete.")
        a2 = self._make_agent("second", "Summary written.")

        result = (
            Orchestrator()
            .add_agent(a1, "Research topic X")
            .add_agent(a2, "Summarise the research")
            .run()
        )

        assert result.final_output == "Summary written."
        assert len(result.steps) == 2

        # Verify second agent received first agent's output in its context
        call_kwargs = a2._client.messages.create.call_args.kwargs
        second_prompt = call_kwargs["messages"][0]["content"]
        assert "Research complete." in second_prompt

    def test_repr(self):
        o = Orchestrator()
        a = Agent(name="x", system="s")
        o.add_agent(a, "p")
        assert "x" in repr(o)

    def test_method_chaining(self):
        o = Orchestrator()
        a = Agent(name="chain", system="s")
        returned = o.add_agent(a, "prompt")
        assert returned is o
