"""Tests for the tool system."""

from __future__ import annotations

import json

import pytest

from ai_ents.tools import Tool, execute_tool, tool


# ---------------------------------------------------------------------------
# @tool decorator
# ---------------------------------------------------------------------------


def test_tool_decorator_creates_tool_instance():
    @tool("Adds two integers")
    def add(a: int, b: int) -> int:
        return a + b

    assert isinstance(add, Tool)
    assert add.name == "add"
    assert add.description == "Adds two integers"


def test_tool_is_callable():
    @tool("Returns the length of a string")
    def str_len(s: str) -> int:
        return len(s)

    assert str_len(s="hello") == 5


def test_tool_required_params_detected():
    @tool("Multiply two numbers")
    def multiply(x: int, y: int) -> int:
        return x * y

    required = multiply.parameters["required"]
    assert "x" in required
    assert "y" in required


def test_tool_optional_param_not_required():
    @tool("Greet someone")
    def greet(name: str, greeting: str = "Hello") -> str:
        return f"{greeting}, {name}!"

    required = greet.parameters["required"]
    assert "name" in required
    assert "greeting" not in required


# ---------------------------------------------------------------------------
# to_api_schema
# ---------------------------------------------------------------------------


def test_to_api_schema_shape():
    @tool("Echo back the input")
    def echo(message: str) -> str:
        return message

    schema = echo.to_api_schema()
    assert schema["name"] == "echo"
    assert schema["description"] == "Echo back the input"
    assert "input_schema" in schema
    assert schema["input_schema"]["type"] == "object"
    assert "message" in schema["input_schema"]["properties"]


# ---------------------------------------------------------------------------
# execute_tool
# ---------------------------------------------------------------------------


def test_execute_tool_success():
    @tool("Square a number")
    def square(n: int) -> int:
        return n * n

    result = execute_tool([square], "square", {"n": 5})
    assert result == "25"


def test_execute_tool_missing_tool():
    result = execute_tool([], "nonexistent", {})
    assert "not found" in result


def test_execute_tool_exception_handling():
    @tool("Always fails")
    def fail(x: str) -> str:
        raise ValueError("intentional error")

    result = execute_tool([fail], "fail", {"x": "boom"})
    assert "Error" in result
    assert "intentional error" in result


def test_execute_tool_dict_result_serialised_as_json():
    @tool("Returns a dict")
    def info(key: str) -> dict:  # type: ignore[type-arg]
        return {"key": key, "value": 42}

    result = execute_tool([info], "info", {"key": "test"})
    parsed = json.loads(result)
    assert parsed["key"] == "test"
    assert parsed["value"] == 42
