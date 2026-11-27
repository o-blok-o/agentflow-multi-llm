"""Typed @tool schema generator, registry, and production-safe built-in tools."""

from __future__ import annotations

import ast
import inspect
import ipaddress
import json
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints
from urllib.parse import urlparse

_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable for a registered agent tool."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    fn: Callable[..., str]

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        }


def tool(fn: Callable[..., str]) -> Callable[..., str]:
    """Attach a generated JSON Schema ToolSpec to a typed Python function."""
    sig = inspect.signature(fn)
    hints = get_type_hints(fn)
    properties: dict[str, dict[str, str]] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        py_type = hints.get(param_name, str)
        json_type = _JSON_TYPES.get(py_type, "string")
        properties[param_name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    doc = (inspect.getdoc(fn) or fn.__name__).strip().splitlines()[0]
    fn._tool_spec = ToolSpec(  # type: ignore[attr-defined]
        name=fn.__name__,
        description=doc,
        parameters_schema={
            "type": "object",
            "properties": properties,
            "required": required,
        },
        fn=fn,
    )
    return fn


class ToolRegistry:
    """Validates and executes registered tools safely."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, fn: Callable[..., str]) -> None:
        spec = getattr(fn, "_tool_spec", None)
        if spec is None:
            fn = tool(fn)
            spec = getattr(fn, "_tool_spec")
        self._tools[spec.name] = spec

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"Error: unknown tool '{name}'."
        required = spec.parameters_schema.get("required", [])
        for req in required:
            if req not in arguments:
                return f"Error: missing required argument '{req}' for tool '{name}'."
        allowed = set(spec.parameters_schema.get("properties", {}).keys())
        filtered = {k: v for k, v in arguments.items() if k in allowed}
        try:
            return str(spec.fn(**filtered))
        except Exception as exc:  # noqa: BLE001 - safe tool boundary
            return f"Error executing '{name}': {exc}"


_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent out of safe bounds (|exp| <= 100).")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ValueError("Division by zero.")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError(f"Disallowed syntax in math expression: {type(node).__name__}")


@tool
def safe_calculator(expression: str) -> str:
    """Safely evaluate arithmetic expressions (+, -, *, /, %, **, parentheses) using AST whitelist."""
    tree = ast.parse(expression.strip(), mode="eval")
    value = _eval_ast_node(tree)
    if value.is_integer():
        return str(int(value))
    return f"{value:.6g}"


@tool
def extract_json_field(json_text: str, key_path: str) -> str:
    """Extract a nested field from JSON using a dot-separated key_path (e.g., user.profile.role)."""
    data = json.loads(json_text)
    current: Any = data
    for part in key_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and 0 <= int(part) < len(current):
            current = current[int(part)]
        else:
            return f"Key path '{key_path}' not found."
    return json.dumps(current, ensure_ascii=False) if isinstance(current, (dict, list)) else str(current)


@tool
def inspect_url_safety(url: str) -> str:
    """Inspect a URL for transport security, IP literals, suspicious ports, or punycode domains."""
    parsed = urlparse(url.strip())
    flags: list[str] = []
    if parsed.scheme.lower() != "https":
        flags.append(f"non-https scheme ({parsed.scheme or 'missing'})")
    host = parsed.hostname or ""
    if not host:
        flags.append("missing hostname")
    else:
        try:
            ipaddress.ip_address(host)
            flags.append("raw IP literal host")
        except ValueError:
            pass
        if "xn--" in host.lower():
            flags.append("punycode/IDN domain")
    if parsed.port and parsed.port not in {80, 443}:
        flags.append(f"non-standard port ({parsed.port})")
    if parsed.username or parsed.password:
        flags.append("embedded credentials in URL")

    if not flags:
        return f"SAFE: '{url}' uses HTTPS with standard host '{host}'."
    return f"RISK: '{url}' flagged for {', '.join(flags)}."


_EMBEDDED_KB: list[tuple[str, str]] = [
    (
        "Uzbekistan Law LRU-547",
        "Uzbekistan Law on Personal Data (LRU-547) requires consent, data minimization, and cross-border safeguards (Art. 15) when sending PII to external LLM APIs.",
    ),
    (
        "Model Context Protocol (MCP)",
        "MCP is an open JSON-RPC 2.0 protocol over stdio or HTTP/SSE allowing LLM clients to discover tools and resources cleanly.",
    ),
    (
        "Hybrid RAG & RRF",
        "Combining SQLite FTS5 BM25 lexical search with TF-IDF cosine similarity via Reciprocal Rank Fusion improves recall across exact terms and natural language queries.",
    ),
]


@tool
def search_knowledge(query: str) -> str:
    """Search the built-in AI Engineering & Cyber Law knowledge snippets."""
    tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9_-]+", query) if len(t) > 1}
    scored: list[tuple[int, str, str]] = []
    for title, body in _EMBEDDED_KB:
        hay = f"{title} {body}".lower()
        hits = sum(1 for tok in tokens if tok in hay)
        if hits > 0:
            scored.append((hits, title, body))
    scored.sort(key=lambda item: -item[0])
    if not scored:
        return "No matching knowledge snippet found."
    top = scored[0]
    return f"[{top[1]}] {top[2]}"


def create_default_registry() -> ToolRegistry:
    """Build a ToolRegistry pre-loaded with all default safe tools."""
    registry = ToolRegistry()
    for fn in (safe_calculator, extract_json_field, inspect_url_safety, search_knowledge):
        registry.register(fn)
    return registry
