# Deep Research

A compact LangGraph workflow for scoping research tasks. It checks whether a
user request needs clarification, then turns the conversation into a structured
research brief for downstream research agents.

## Setup

```bash
uv sync
```

Create a `.env` file with:

```bash
ARK_API_KEY=your_ark_api_key
```

For LangSmith evaluation, also add:

```bash
LANGSMITH_API_KEY=your_langsmith_api_key
```

## Run

Start the LangGraph development server:

```bash
uv run langgraph dev
```

The project exposes one graph:

- `scope_research`: `src/deep_research/research_agent_scope.py:scope_research`

You can also run the placeholder Python entrypoint:

```bash
uv run python main.py
```

## Evaluate

Run the LangSmith evaluation script:

```bash
uv run python src/deep_research/laj_evaluator.py
```
