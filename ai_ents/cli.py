"""CLI for ai-ents — run agents from the command line."""

from __future__ import annotations

import os
import sys

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from ai_ents.agent import Agent
from ai_ents.tools import tool

app = typer.Typer(
    name="ai-ents",
    help="Run and manage AI agents powered by Claude.",
    add_completion=False,
)
console = Console()


# ---------------------------------------------------------------------------
# Built-in tools available in the default CLI agent
# ---------------------------------------------------------------------------


@tool("Read the contents of a local file and return them as a string")
def read_file(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: file not found — {path}"
    except PermissionError:
        return f"Error: permission denied — {path}"


@tool("List files and directories at the given path")
def list_directory(path: str) -> str:
    import os as _os

    try:
        entries = _os.listdir(path)
        return "\n".join(sorted(entries))
    except FileNotFoundError:
        return f"Error: directory not found — {path}"


@tool("Run a safe, read-only shell command and return its stdout")
def run_command(command: str) -> str:
    import shlex
    import subprocess

    # Allowlist of safe read-only commands
    safe_prefixes = ("ls", "cat", "echo", "pwd", "python", "pip", "git log", "git status", "git diff")
    cmd_stripped = command.strip()
    if not any(cmd_stripped.startswith(p) for p in safe_prefixes):
        return f"Blocked: only read-only commands are permitted. Got: {command!r}"

    try:
        result = subprocess.run(
            shlex.split(cmd_stripped),
            capture_output=True,
            text=True,
            timeout=15,
        )
        output = result.stdout + result.stderr
        return output[:4000] or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 15 s"
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@app.command()
def run(
    prompt: str = typer.Argument(..., help="The task or question for the agent"),
    system: str = typer.Option(
        "You are a helpful AI assistant. Use the available tools when useful.",
        "--system",
        "-s",
        help="System prompt for the agent",
    ),
    model: str = typer.Option(
        Agent.DEFAULT_MODEL,
        "--model",
        "-m",
        help="Claude model ID",
    ),
    no_tools: bool = typer.Option(False, "--no-tools", help="Disable built-in tools"),
) -> None:
    """Run a one-shot agent with the given prompt."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        console.print("[red]Error:[/red] ANTHROPIC_API_KEY environment variable is not set.")
        raise typer.Exit(1)

    tools = [] if no_tools else [read_file, list_directory, run_command]

    agent = Agent(name="cli-agent", system=system, tools=tools, model=model)

    console.print(
        Panel(f"[bold cyan]Agent:[/bold cyan] {agent.name}  [dim]model={model}[/dim]"),
        highlight=False,
    )

    with console.status("[bold green]Thinking...[/bold green]"):
        result = agent.run(prompt)

    console.print(Panel(Markdown(result.output), title="[bold]Response[/bold]", border_style="green"))

    if result.tool_calls:
        table = Table(title="Tool calls", show_lines=True)
        table.add_column("Tool", style="cyan")
        table.add_column("Input", style="yellow", no_wrap=False)
        table.add_column("Result snippet", style="dim", no_wrap=False)
        for call in result.tool_calls:
            snippet = str(call["result"])[:120] + ("…" if len(str(call["result"])) > 120 else "")
            table.add_row(call["tool"], str(call["input"]), snippet)
        console.print(table)

    if result.usage:
        console.print(
            f"[dim]Tokens — input: {result.usage['input_tokens']}, "
            f"output: {result.usage['output_tokens']}[/dim]"
        )


@app.command()
def version() -> None:
    """Print the current ai-ents version."""
    from ai_ents import __version__
    console.print(f"ai-ents v{__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
