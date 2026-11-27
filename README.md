# AgentFlow Multi-LLM (`agentflow-multi-llm`)

A lightweight, strongly typed **ReAct AI Agent Framework** in pure Python featuring automatic `@tool` JSON Schema generation, an **AST-whitelisted calculator** (zero `eval()`), persistent **SQLite session memory**, **Multi-LLM adapters** (`Gemini`, `OpenAI`, `Claude` + offline deterministic planner), loop protection, and an **8-case automated eval harness**.

## Architecture

```mermaid
flowchart TD
    Goal["User Goal + SQLite Memory"] --> Runner["AgentRunner (ReAct Loop + Loop Guard)"]
    Runner --> Provider["Multi-LLM Provider (Gemini / OpenAI / Claude / Demo)"]
    Provider -->|"JSON Tool Call"| Registry["ToolRegistry (@tool Schema Validator)"]
    Registry --> Tools["safe_calculator (AST) · inspect_url_safety · extract_json_field · search_knowledge"]
    Tools -->|"Observation"| Runner
    Runner --> Evals["8-Case Eval Suite (Scorecard)"]
```

## Quickstart

```bash
# Run unit tests
python -m unittest discover -s tests -v

# Run a single ReAct goal with trace output
python cli.py run "What is (1250 * 12) + 4500?"

# Run the 8-case automated eval benchmark
python cli.py eval
```
