"""Example: a code-review agent that analyses a Python file.

Run with:
    ANTHROPIC_API_KEY=sk-... python examples/code_review_agent.py <path/to/file.py>
"""

from __future__ import annotations

import os
import sys

from ai_ents import Agent, tool


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool("Read the source code of a file from disk")
def read_source(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {path}"


@tool("Count the lines of code in a file, excluding blank lines and comments")
def count_loc(path: str) -> str:
    try:
        with open(path) as f:
            lines = f.readlines()
        loc = sum(
            1
            for line in lines
            if line.strip() and not line.strip().startswith("#")
        )
        return f"{loc} lines of code (excluding blanks and comments)"
    except FileNotFoundError:
        return f"File not found: {path}"


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

CODE_REVIEWER = Agent(
    name="code-reviewer",
    system=(
        "You are a senior Python engineer performing a code review. "
        "Read the provided file carefully. Your review must cover:\n"
        "1. **Summary** — what the code does\n"
        "2. **Strengths** — what is done well\n"
        "3. **Issues** — bugs, security concerns, or anti-patterns\n"
        "4. **Suggestions** — concrete, prioritised improvements\n\n"
        "Be direct and constructive. Format your output in Markdown."
    ),
    tools=[read_source, count_loc],
)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY to run this example.")
        return

    target = sys.argv[1] if len(sys.argv) > 1 else __file__
    print(f"Reviewing: {target}\n")

    result = CODE_REVIEWER.run(f"Please review the file at path: {target}")

    print(result.output)
    print(f"\n[tokens — in: {result.usage.get('input_tokens', 0)}, out: {result.usage.get('output_tokens', 0)}]")


if __name__ == "__main__":
    main()
