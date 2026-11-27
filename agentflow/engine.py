"""ReAct execution engine with loop protection, timing traces, and memory."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from agentflow.memory import SQLiteMemory
from agentflow.providers import BaseAgentProvider
from agentflow.tools import ToolRegistry


@dataclass(frozen=True)
class TraceStep:
    """Single Thought -> Action -> Observation step."""

    step_num: int
    thought: str
    action: str
    observation: str
    duration_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AgentRunResult:
    """Complete execution trace and outcome for an agent run."""

    goal: str
    answer: str
    steps: list[TraceStep]
    total_ms: float
    succeeded: bool
    stop_reason: str
    provider: str


class AgentRunner:
    """Runs bounded ReAct Thought-Action-Observation loops."""

    def __init__(
        self,
        provider: BaseAgentProvider,
        registry: ToolRegistry,
        memory: SQLiteMemory | None = None,
        max_steps: int = 6,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.memory = memory
        self.max_steps = max_steps

    def run(self, goal: str, session_id: str = "default") -> AgentRunResult:
        t_start = time.perf_counter()
        transcript: list[dict[str, str]] = []
        if self.memory is not None:
            for item in self.memory.get_history(session_id, limit=6):
                transcript.append({"role": item["role"], "content": item["content"]})
            self.memory.append(session_id, "user", goal)

        steps: list[TraceStep] = []
        seen_calls: set[str] = set()
        specs = self.registry.list_specs()

        for idx in range(1, self.max_steps + 1):
            step_t0 = time.perf_counter()
            action = self.provider.next_action(goal, specs, transcript)

            if action.kind == "final_answer":
                step_ms = round((time.perf_counter() - step_t0) * 1000, 2)
                steps.append(
                    TraceStep(
                        step_num=idx,
                        thought=action.thought,
                        action="final_answer",
                        observation=action.answer,
                        duration_ms=step_ms,
                    )
                )
                if self.memory is not None:
                    self.memory.append(session_id, "assistant", action.answer)
                return AgentRunResult(
                    goal=goal,
                    answer=action.answer,
                    steps=steps,
                    total_ms=round((time.perf_counter() - t_start) * 1000, 2),
                    succeeded=True,
                    stop_reason="final_answer",
                    provider=self.provider.name,
                )

            call_sig = f"{action.tool_name}({json.dumps(action.tool_args or {}, sort_keys=True)})"
            if call_sig in seen_calls:
                obs = f"Loop guard triggered: repeated call {call_sig}."
                steps.append(
                    TraceStep(
                        step_num=idx,
                        thought=action.thought,
                        action=call_sig,
                        observation=obs,
                        duration_ms=round((time.perf_counter() - step_t0) * 1000, 2),
                    )
                )
                return AgentRunResult(
                    goal=goal,
                    answer=obs,
                    steps=steps,
                    total_ms=round((time.perf_counter() - t_start) * 1000, 2),
                    succeeded=False,
                    stop_reason="loop_guard",
                    provider=self.provider.name,
                )

            seen_calls.add(call_sig)
            obs = self.registry.invoke(action.tool_name, action.tool_args or {})
            transcript.append({"role": "action", "content": call_sig})
            transcript.append({"role": "observation", "content": obs})
            steps.append(
                TraceStep(
                    step_num=idx,
                    thought=action.thought,
                    action=call_sig,
                    observation=obs,
                    duration_ms=round((time.perf_counter() - step_t0) * 1000, 2),
                )
            )

        return AgentRunResult(
            goal=goal,
            answer="Stopped after reaching max_steps without a final answer.",
            steps=steps,
            total_ms=round((time.perf_counter() - t_start) * 1000, 2),
            succeeded=False,
            stop_reason="max_steps",
            provider=self.provider.name,
        )


def export_trace_markdown(result: AgentRunResult) -> str:
    """Format an AgentRunResult trace as a readable Markdown table."""
    lines = [
        f"### Run Summary (`provider={result.provider}`, `stop={result.stop_reason}`, `{result.total_ms} ms`)",
        f"**Answer:** {result.answer}",
        "",
        "| Step | Thought | Action | Observation | ms |",
        "|---:|---|---|---|---:|",
    ]
    for s in result.steps:
        obs = s.observation.replace("|", "\\|").replace("\n", " ")[:90]
        lines.append(f"| {s.step_num} | {s.thought} | `{s.action}` | {obs} | {s.duration_ms} |")
    return "\n".join(lines)
