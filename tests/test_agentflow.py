"""Unit tests for AgentFlow tools, AST safety, memory, ReAct engine, and eval suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agentflow.engine import AgentRunner
from agentflow.evals import run_eval_suite
from agentflow.memory import SQLiteMemory
from agentflow.providers import AgentAction, BaseAgentProvider, RuleBasedDemoProvider
from agentflow.tools import create_default_registry, safe_calculator


class _LoopingProvider(BaseAgentProvider):
    name = "looping"

    def next_action(self, goal, tools, transcript) -> AgentAction:
        return AgentAction(
            kind="tool_call",
            thought="Repeat the exact same tool call.",
            tool_name="safe_calculator",
            tool_args={"expression": "2 + 2"},
        )


class AgentFlowTests(unittest.TestCase):
    def test_ast_calculator_blocks_code_injection(self) -> None:
        self.assertEqual(safe_calculator("(10 + 5) * 3"), "45")
        with self.assertRaises(ValueError):
            safe_calculator("__import__('os').system('echo pwn')")
        with self.assertRaises(ValueError):
            safe_calculator("2 ** 500")

    def test_tool_schema_generation(self) -> None:
        registry = create_default_registry()
        spec = registry.get("extract_json_field")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.parameters_schema["required"], ["json_text", "key_path"])

    def test_loop_guard_terminates_repeated_calls(self) -> None:
        runner = AgentRunner(provider=_LoopingProvider(), registry=create_default_registry(), max_steps=5)
        res = runner.run("Loop forever")
        self.assertFalse(res.succeeded)
        self.assertEqual(res.stop_reason, "loop_guard")

    def test_sqlite_memory_persists_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = SQLiteMemory(Path(tmp) / "mem.db")
            runner = AgentRunner(
                provider=RuleBasedDemoProvider(),
                registry=create_default_registry(),
                memory=mem,
            )
            res = runner.run("Calculate 12 * 12", session_id="s1")
            self.assertTrue(res.succeeded)
            history = mem.get_history("s1")
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["role"], "user")
            self.assertEqual(history[1]["role"], "assistant")

    def test_eval_suite_passes_100_percent_on_demo_provider(self) -> None:
        report = run_eval_suite(RuleBasedDemoProvider())
        self.assertEqual(report["passed"], 8)
        self.assertEqual(report["total"], 8)
        self.assertEqual(report["pass_rate"], 100.0)


if __name__ == "__main__":
    unittest.main()
