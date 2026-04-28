# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

`ai-ents` is a small Python framework (Python >=3.11) for building Claude-powered agents and chaining them into pipelines. The package is published as a console script `ai-ents` via `pyproject.toml`.

## Common commands

```bash
# Install (editable) with dev extras
pip install -e ".[dev]"

# Required for any non-mocked run / example
export ANTHROPIC_API_KEY=sk-...

# Run the full test suite (no API calls — fully mocked)
pytest -v

# Run a single test file / class / test
pytest tests/test_agent.py -v
pytest tests/test_agent.py::TestOrchestrator -v
pytest tests/test_agent.py::TestAgent::test_run_with_tool_call -v

# Run with coverage (pytest-cov is in dev extras)
pytest --cov=ai_ents

# Use the CLI
ai-ents run "What Python files are in the current directory?"
ai-ents run "Explain recursion" --no-tools
ai-ents version

# Run the example pipelines
python examples/research_agent.py
python examples/code_review_agent.py
```

`pyproject.toml` sets `asyncio_mode = "auto"` and `testpaths = ["tests"]`, so pytest discovers tests from `tests/` automatically.

## Architecture

Three layers, all in `ai_ents/`:

1. **`tools.py` — tool system.** `@tool("description")` wraps a plain Python function into a `Tool` dataclass. `_build_parameter_schema` introspects the function's signature + type hints to generate a JSON-schema `input_schema` (mapping `str/int/float/bool/list/dict` → JSON types; params without defaults become `required`). `Tool.to_api_schema()` produces the exact dict shape the Anthropic Messages API expects. `execute_tool(tools, name, inputs)` looks up the tool by name, invokes it with `**inputs`, JSON-serialises non-string return values, and returns error strings instead of raising — so failures flow back to the model as observable tool results.

2. **`agent.py` — `Agent` + `AgentResult`.** `Agent.run()` implements a standard Claude messages loop:
   - sends `system` + `messages` (and `tools` if any) to `client.messages.create`,
   - on `stop_reason == "tool_use"`: appends the assistant message, executes each `tool_use` block via `execute_tool`, appends a user message with `tool_result` blocks, and loops,
   - on `stop_reason == "end_turn"`: extracts text and returns an `AgentResult` (output, tool-call log, accumulated token usage, model id),
   - bounded by `max_iterations` (default 10).

   `context: dict` is rendered as `"Context:\n{k}: {v}\n\n{prompt}"` and prepended to the user message — this is how the Orchestrator passes data between steps. The Anthropic client is created lazily from `ANTHROPIC_API_KEY` but can be injected for testing.

3. **`orchestrator.py` — `Orchestrator`.** Sequential pipeline: `add_agent(agent, prompt, context_key="previous_output")` is chainable and returns `self`. `run()` feeds each step's `AgentResult.output` into the next step's `context[context_key]`. Returns an `OrchestratorResult` with per-step records and a `final_output`.

`ai_ents/__init__.py` re-exports `Agent`, `AgentResult`, `Tool`, `tool`, `Orchestrator` — import from the package root.

## CLI specifics (`ai_ents/cli.py`)

The `ai-ents run` command builds a default agent with three built-in tools: `read_file`, `list_directory`, and `run_command`. **`run_command` is intentionally restricted** to a hardcoded allowlist of read-only prefixes (`ls`, `cat`, `echo`, `pwd`, `python`, `pip`, `git log`, `git status`, `git diff`) with a 15s timeout and 4000-char output cap. Preserve this safety boundary when modifying the CLI; do not broaden the allowlist casually or remove the timeout/output cap.

## Testing conventions

Tests **never hit the real Anthropic API**. The pattern is to build fake responses with `SimpleNamespace`/`MagicMock` and patch `agent._client.messages.create`:

- `_make_text_response(text, stop_reason="end_turn")` — a final assistant message
- `_make_tool_use_response(tool_name, tool_id, inputs)` — a `tool_use` stop, exercising the loop

For multi-turn flows pass `side_effect=[response1, response2, ...]` so successive `create()` calls return the scripted sequence. Mirror this when adding tests for new agent behaviour.

## Conventions

- Default model lives in `Agent.DEFAULT_MODEL` — change it in one place.
- Tool functions should accept simple JSON-serialisable parameter types (those mapped in `tools._build_parameter_schema`); other annotations silently fall back to `"string"`.
- Tools must return `str` or a JSON-serialisable value (lists/dicts are auto-JSON-encoded by `execute_tool`).
- All modules use `from __future__ import annotations`; keep that when adding new files.
