# Deep Research

A compact LangGraph project for research workflows. It includes a scoping graph
that clarifies user requests and turns them into structured research briefs, plus
a researcher graph that performs iterative Tavily searches, reflects on gaps, and
compresses the findings for downstream use.

## Graphs

- `scope_research`: clarifies the user's request and writes a structured research
  brief from the conversation.
- `researcher_agent`: uses Tavily search and a reflection tool to gather evidence,
  then compresses the research trace into concise notes.

## Setup

```bash
uv sync
```

Create a `.env` file with:

```bash
ARK_API_KEY=your_ark_api_key
TAVILY_API_KEY=your_tavily_api_key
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

The project exposes two graphs:

- `scope_research`: `src/deep_research/research_agent_scope.py:scope_research`
- `researcher_agent`: `src/deep_research/research_agent.py:researcher_agent`

You can also run the placeholder Python entrypoint:

```bash
uv run python main.py
```

## Evaluate

Run the LangSmith evaluation script:

```bash
uv run python src/deep_research/laj_evaluator.py
```
