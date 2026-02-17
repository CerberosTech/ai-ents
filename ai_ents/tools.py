"""Tool definition system for ai-ents agents."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, get_type_hints


@dataclass
class Tool:
    """Represents a callable tool an agent can use."""

    name: str
    description: str
    fn: Callable[..., Any]
    parameters: dict[str, Any] = field(default_factory=dict)

    def __call__(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)

    def to_api_schema(self) -> dict[str, Any]:
        """Convert to Anthropic tool API format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": self.parameters.get("properties", {}),
                "required": self.parameters.get("required", []),
            },
        }


def _build_parameter_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Introspect a function to build a JSON schema for its parameters."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    type_map: dict[Any, str] = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }

    properties: dict[str, dict[str, str]] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param_name == "self":
            continue

        py_type = hints.get(param_name, str)
        json_type = type_map.get(py_type, "string")
        doc_line = ""

        # Pull inline description from param default if it's a string sentinel
        properties[param_name] = {"type": json_type, "description": doc_line}

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {"properties": properties, "required": required}


def tool(description: str) -> Callable[[Callable[..., Any]], Tool]:
    """Decorator to turn a plain function into a Tool.

    Usage::

        @tool("Adds two numbers together")
        def add(a: int, b: int) -> int:
            return a + b
    """

    def decorator(fn: Callable[..., Any]) -> Tool:
        params = _build_parameter_schema(fn)
        return Tool(
            name=fn.__name__,
            description=description,
            fn=fn,
            parameters=params,
        )

    return decorator


def execute_tool(tools: list[Tool], name: str, inputs: dict[str, Any]) -> str:
    """Find and execute a tool by name, returning a string result."""
    registry = {t.name: t for t in tools}
    if name not in registry:
        return f"Error: tool '{name}' not found. Available: {list(registry.keys())}"
    try:
        result = registry[name](**inputs)
        return json.dumps(result) if not isinstance(result, str) else result
    except Exception as exc:
        return f"Error executing tool '{name}': {exc}"
