"""Example: a research-then-summarise multi-agent pipeline.

Run with:
    ANTHROPIC_API_KEY=sk-... python examples/research_agent.py
"""

from __future__ import annotations

import json
import os

from ai_ents import Agent, Orchestrator, tool


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool("Fetch the plain-text content of a web page (simulated for demo)")
def fetch_page(url: str) -> str:
    # In a real project you'd call httpx/requests here.
    return (
        f"[Simulated content for {url}]\n"
        "Quantum computing uses quantum-mechanical phenomena such as superposition and "
        "entanglement to perform computation. Unlike classical bits, qubits can represent "
        "0 and 1 simultaneously. Major players include IBM, Google, and IonQ."
    )


@tool("Search the web and return a list of relevant URLs (simulated for demo)")
def web_search(query: str) -> str:
    results = [
        {"title": f"Result 1 for '{query}'", "url": "https://example.com/1"},
        {"title": f"Result 2 for '{query}'", "url": "https://example.com/2"},
    ]
    return json.dumps(results)


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

RESEARCHER = Agent(
    name="researcher",
    system=(
        "You are a thorough research assistant. "
        "Use the available tools to gather information on the topic you are given. "
        "Compile a detailed set of notes with key facts and sources."
    ),
    tools=[web_search, fetch_page],
)

WRITER = Agent(
    name="writer",
    system=(
        "You are an expert technical writer. "
        "Given research notes in your context, write a clear, concise executive summary "
        "in Markdown suitable for a non-technical audience. Keep it under 300 words."
    ),
)

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY to run this example.")
        return

    pipeline = (
        Orchestrator()
        .add_agent(RESEARCHER, prompt="Research the current state of quantum computing")
        .add_agent(WRITER, prompt="Write an executive summary based on the research notes")
    )

    print("Running research pipeline...\n")
    result = pipeline.run()

    print("=" * 60)
    print(result.final_output)
    print("=" * 60)

    for i, step in enumerate(result.steps, 1):
        calls = step["result"].tool_calls
        print(f"\nStep {i} ({step['agent']}): {len(calls)} tool call(s)")
        for call in calls:
            print(f"  · {call['tool']}({list(call['input'].values())[0]!r:.60}...)")


if __name__ == "__main__":
    main()
