# ai-ents

A lightweight Python framework for building and orchestrating AI agents powered by Claude.

## Features

- **`Agent`** — A Claude-backed agent that can use custom tools to complete tasks
- **`@tool` decorator** — Turn any Python function into a tool with a single line
- **`Orchestrator`** — Chain multiple agents into a sequential pipeline, passing context between steps
- **CLI** — Run agents directly from the terminal

## Installation

```bash
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-...
```

## Quick start

```python
from ai_ents import Agent, tool

@tool("Returns the current word count of a string")
def word_count(text: str) -> int:
    return len(text.split())

agent = Agent(
    name="editor",
    system="You are a helpful writing assistant.",
    tools=[word_count],
)

result = agent.run("How many words are in 'the quick brown fox'?")
print(result)
```

## Multi-agent pipeline

```python
from ai_ents import Agent, Orchestrator

researcher = Agent(name="researcher", system="Gather detailed notes on the topic.")
writer     = Agent(name="writer",     system="Write a concise summary from the notes.")

result = (
    Orchestrator()
    .add_agent(researcher, prompt="Research climate change solutions")
    .add_agent(writer,     prompt="Write an executive summary")
    .run()
)

print(result.final_output)
```

## CLI

```bash
# Ask a one-shot question (with built-in file/shell tools)
ai-ents run "What Python files are in the current directory?"

# Pass a custom system prompt
ai-ents run "Review this code" --system "You are a senior engineer."

# Disable built-in tools
ai-ents run "Explain recursion" --no-tools

# Print version
ai-ents version
```

## Project layout

```
ai_ents/
  agent.py        # Agent class and AgentResult
  tools.py        # Tool dataclass, @tool decorator, execute_tool()
  orchestrator.py # Orchestrator (multi-agent pipeline)
  cli.py          # Typer CLI
examples/
  research_agent.py     # Researcher -> Writer pipeline
  code_review_agent.py  # Code review agent
tests/
  test_agent.py   # Agent & Orchestrator unit tests (fully mocked)
  test_tools.py   # Tool system unit tests
```

## Running tests

```bash
pytest -v
```

## Architecture

```
User prompt
    |
    v
+---------+   tool calls   +--------------+
|  Agent  | <----------->  | Tool registry |
| (Claude)|                |  (your fns)  |
+---------+                +--------------+
    |
    v output
+--------------+
| Orchestrator |  (optional -- chains multiple Agents)
+--------------+
```

Each `Agent` runs a standard Claude messages loop: it sends the prompt, handles `tool_use`
stop reasons by executing the relevant tool and feeding the result back, and returns when
the model emits `end_turn`.
