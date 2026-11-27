"""CLI entrypoint for running AgentFlow goals and automated eval benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from agentflow.engine import AgentRunner, export_trace_markdown
from agentflow.evals import format_scorecard, run_eval_suite
from agentflow.memory import SQLiteMemory
from agentflow.providers import get_agent_provider
from agentflow.tools import create_default_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentFlow Multi-LLM CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a goal through the ReAct engine")
    run_p.add_argument("goal", help="Goal or prompt to solve")
    run_p.add_argument("--provider", default="auto", choices=["auto", "demo", "gemini", "openai", "claude"])
    run_p.add_argument("--session", default="cli-session")

    eval_p = sub.add_parser("eval", help="Run the 8-case automated eval suite")
    eval_p.add_argument("--provider", default="demo", choices=["demo", "auto", "gemini", "openai", "claude"])

    args = parser.parse_args()

    if args.command == "run":
        memory = SQLiteMemory(Path(__file__).resolve().parent / "data" / "agentflow.db")
        runner = AgentRunner(
            provider=get_agent_provider(args.provider),
            registry=create_default_registry(),
            memory=memory,
        )
        res = runner.run(args.goal, session_id=args.session)
        print(export_trace_markdown(res))
    elif args.command == "eval":
        report = run_eval_suite(get_agent_provider(args.provider))
        print(format_scorecard(report))


if __name__ == "__main__":
    main()
