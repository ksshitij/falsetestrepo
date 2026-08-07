"""API layer — intentionally insecure (demo material for the AI reviewer)."""

import json


def render(expression: str, scope: dict) -> str:
    # BAD: eval() of caller-provided input — arbitrary code execution.
    result = eval(expression, {"__builtins__": {}}, scope)
    return json.dumps(result)


def store(config: dict, key: str, value: str) -> None:
    # BAD: config stores are written without validation; key is not sanitized.
    config[key] = value
