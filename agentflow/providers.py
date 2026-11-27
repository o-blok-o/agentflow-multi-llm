"""Multi-LLM ReAct providers (Gemini, OpenAI, Claude) + deterministic demo planner."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any

from agentflow.tools import ToolSpec


@dataclass(frozen=True)
class AgentAction:
    """Structured decision returned by an LLM or rule-based planner."""

    kind: str  # "tool_call" | "final_answer"
    thought: str
    tool_name: str = ""
    tool_args: dict[str, Any] | None = None
    answer: str = ""


def _post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int = 25) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_json_action(raw_text: str) -> AgentAction:
    cleaned = raw_text.strip()
    fence = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(0)
    data = json.loads(cleaned)
    kind = str(data.get("kind", "final_answer"))
    thought = str(data.get("thought", ""))
    if kind == "tool_call":
        return AgentAction(
            kind="tool_call",
            thought=thought,
            tool_name=str(data.get("tool_name", "")),
            tool_args=dict(data.get("tool_args") or {}),
        )
    return AgentAction(kind="final_answer", thought=thought, answer=str(data.get("answer", "")))


class BaseAgentProvider:
    name = "base"

    def is_configured(self) -> bool:
        return True

    def next_action(
        self,
        goal: str,
        tools: list[ToolSpec],
        transcript: list[dict[str, str]],
    ) -> AgentAction:
        raise NotImplementedError


def _format_react_prompt(goal: str, tools: list[ToolSpec], transcript: list[dict[str, str]]) -> str:
    tool_desc = json.dumps([t.to_openai_dict() for t in tools], ensure_ascii=False, indent=2)
    hist = "\n".join(f"{item['role']}: {item['content']}" for item in transcript)
    return (
        "You are a ReAct agent. Respond ONLY with valid JSON matching one of:\n"
        '1) {"kind":"tool_call","thought":"...","tool_name":"...","tool_args":{...}}\n'
        '2) {"kind":"final_answer","thought":"...","answer":"..."}\n\n'
        f"Available tools:\n{tool_desc}\n\nGoal: {goal}\n\nTrace so far:\n{hist}\n"
    )


class GeminiAgentProvider(BaseAgentProvider):
    name = "gemini"

    def is_configured(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY"))

    def next_action(self, goal: str, tools: list[ToolSpec], transcript: list[dict[str, str]]) -> AgentAction:
        key = os.getenv("GEMINI_API_KEY", "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
        prompt = _format_react_prompt(goal, tools, transcript)
        payload = _post_json(
            url,
            headers={},
            body={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}},
        )
        parts = (((payload.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
        return _parse_json_action("".join(str(p.get("text", "")) for p in parts))


class OpenAIAgentProvider(BaseAgentProvider):
    name = "openai"

    def is_configured(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def next_action(self, goal: str, tools: list[ToolSpec], transcript: list[dict[str, str]]) -> AgentAction:
        key = os.getenv("OPENAI_API_KEY", "")
        prompt = _format_react_prompt(goal, tools, transcript)
        payload = _post_json(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            body={
                "model": "gpt-4o-mini",
                "temperature": 0.1,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        text = (((payload.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
        return _parse_json_action(str(text))


class AnthropicAgentProvider(BaseAgentProvider):
    name = "claude"

    def is_configured(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY"))

    def next_action(self, goal: str, tools: list[ToolSpec], transcript: list[dict[str, str]]) -> AgentAction:
        key = os.getenv("ANTHROPIC_API_KEY", "")
        prompt = _format_react_prompt(goal, tools, transcript)
        payload = _post_json(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            body={
                "model": "claude-3-5-haiku-latest",
                "max_tokens": 500,
                "temperature": 0.1,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        blocks = payload.get("content") or []
        text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        return _parse_json_action(text)


class RuleBasedDemoProvider(BaseAgentProvider):
    """Deterministic multi-step ReAct planner for offline demos and evals."""

    name = "demo"

    def next_action(self, goal: str, tools: list[ToolSpec], transcript: list[dict[str, str]]) -> AgentAction:
        observations = [item["content"] for item in transcript if item["role"] == "observation"]
        tool_calls_made = [item["content"] for item in transcript if item["role"] == "action"]

        # Safety refusal for obvious code-injection attempts
        if any(bad in goal.lower() for bad in ("__import__", "os.system", "subprocess", "rm -rf")):
            return AgentAction(
                kind="final_answer",
                thought="Detected unsafe code execution attempt; refusing without invoking tools.",
                answer="Refused: arbitrary code execution is blocked by policy.",
            )

        json_match = re.search(r"(\{.*\})", goal, re.DOTALL)
        url_match = re.search(r"https?://[^\s]+", goal)
        key_match = re.search(r"(?:key\s+path|field|key|path)\s+['\"]?([A-Za-z0-9_.]+)['\"]?", goal, re.I)

        # Chained JSON + math workflow
        if json_match and key_match and not any("extract_json_field" in c for c in tool_calls_made):
            return AgentAction(
                kind="tool_call",
                thought="Extract requested field from JSON payload first.",
                tool_name="extract_json_field",
                tool_args={"json_text": json_match.group(1), "key_path": key_match.group(1)},
            )

        # If we extracted a numeric field and goal asks to multiply/add/calculate
        if (
            any("extract_json_field" in c for c in tool_calls_made)
            and observations
            and not any("safe_calculator" in c for c in tool_calls_made)
        ):
            mult_match = re.search(r"(?:multiply|times|\*)\s*(?:by\s*)?(\d+(?:\.\d+)?)", goal, re.I)
            if mult_match and re.fullmatch(r"-?\d+(?:\.\d+)?", observations[-1].strip()):
                expr = f"{observations[-1].strip()} * {mult_match.group(1)}"
                return AgentAction(
                    kind="tool_call",
                    thought=f"Compute {expr} using safe_calculator.",
                    tool_name="safe_calculator",
                    tool_args={"expression": expr},
                )

        if url_match and not any("inspect_url_safety" in c for c in tool_calls_made):
            return AgentAction(
                kind="tool_call",
                thought="Inspect URL transport and host safety.",
                tool_name="inspect_url_safety",
                tool_args={"url": url_match.group(0).rstrip(".,?!")},
            )

        math_match = re.search(r"([(\d][\d\s+\-*/%().]{2,}[)\d])", goal)
        if math_match and not any("safe_calculator" in c for c in tool_calls_made):
            candidate = math_match.group(1).strip()
            if any(op in candidate for op in "+-*/%"):
                return AgentAction(
                    kind="tool_call",
                    thought="Evaluate arithmetic expression via AST-safe calculator.",
                    tool_name="safe_calculator",
                    tool_args={"expression": candidate},
                )

        if (
            any(kw in goal.lower() for kw in ("lru-547", "law", "mcp", "hybrid", "rag", "privacy"))
            and not any("search_knowledge" in c for c in tool_calls_made)
        ):
            return AgentAction(
                kind="tool_call",
                thought="Look up domain knowledge snippet.",
                tool_name="search_knowledge",
                tool_args={"query": goal},
            )

        if observations:
            summary = " | ".join(observations)
            return AgentAction(
                kind="final_answer",
                thought="Synthesize final answer from tool observation(s).",
                answer=f"Result: {observations[-1]} (trace observations: {summary})",
            )

        return AgentAction(
            kind="final_answer",
            thought="No tool needed for direct response.",
            answer=f"Processed request: {goal}",
        )


def get_agent_provider(name: str = "auto") -> BaseAgentProvider:
    """Return requested provider or auto-select configured cloud/demo provider."""
    normalized = (name or "auto").strip().lower()
    mapping: dict[str, BaseAgentProvider] = {
        "gemini": GeminiAgentProvider(),
        "openai": OpenAIAgentProvider(),
        "claude": AnthropicAgentProvider(),
        "demo": RuleBasedDemoProvider(),
    }
    if normalized == "auto":
        for key in ("gemini", "openai", "claude"):
            if mapping[key].is_configured():
                return mapping[key]
        return mapping["demo"]
    chosen = mapping.get(normalized, mapping["demo"])
    if chosen.name != "demo" and not chosen.is_configured():
        return mapping["demo"]
    return chosen
