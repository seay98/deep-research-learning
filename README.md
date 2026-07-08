# Deep Research

A compact LangGraph learning and experimentation project based on the LangChain
Academy "Deep Research with LangGraph" workflow. It explores how to build a
multi-step deep-research system that can clarify user intent, turn conversations
into structured research briefs, coordinate parallel sub-agent research, and
compress web findings into reusable notes. The current implementation exposes
three graph entry points: a scoping graph, a multi-agent research supervisor,
and a focused researcher graph.

## Workflow

1. `scope_research` checks whether the user request is specific enough.
   - If more context is needed, it returns a clarification question.
   - If the request is clear, it writes a structured `research_brief` and seeds
     `supervisor_messages` for the supervisor.
2. `supervisor_agent` coordinates the research plan.
   - It uses `think_tool` for planning and progress checks.
   - It calls `ConductResearch` to delegate standalone sub-topics to researcher
     agents.
   - It can launch up to 3 researcher agents in parallel per iteration.
   - It stops when it calls `ResearchComplete`, reaches the iteration limit, or
     no further tool calls are produced.
3. `researcher_agent` performs focused research for one topic.
   - It uses Tavily search plus `think_tool` in an iterative loop.
   - It summarizes raw webpage content before passing it back to the model.
   - It returns `compressed_research` and `raw_notes` for downstream synthesis.

At the moment, the supervisor aggregates notes for a downstream report writer;
there is not yet a separate final-report graph wired into `langgraph.json`.

## Graphs

The LangGraph development server exposes:

- `scope_research`: `src/deep_research/research_agent_scope.py:scope_research`
- `supervisor_agent`: `src/deep_research/research_agents_supervisor.py:supervisor_agent`
- `researcher_agent`: `src/deep_research/research_agent.py:researcher_agent`

## Setup

Install dependencies:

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

The project currently uses OpenAI-compatible models served through Volcengine
ARK:

- `doubao-seed-1-8-251228` for scoping, research, and webpage summarization.
- `glm-5-2-260617` for research compression and supervisor coordination.

## Run

Start the LangGraph development server:

```bash
uv run langgraph dev
```

Typical usage is to run `scope_research` first with user messages. When it
returns a `research_brief` and `supervisor_messages`, pass those fields into
`supervisor_agent` to collect research notes. `researcher_agent` can also be run
directly for a single focused research topic.

You can also run the placeholder Python entrypoint:

```bash
uv run python main.py
```

## State Shape

`scope_research` accepts LangGraph `messages` and may return:

- `messages`: clarification or verification messages.
- `research_brief`: the structured brief generated from the conversation.
- `supervisor_messages`: the initial message list for supervisor coordination.

`supervisor_agent` accepts:

- `research_brief`: the overall research brief.
- `supervisor_messages`: supervisor message history, usually seeded by
  `scope_research`.

It returns:

- `notes`: compressed research notes extracted from completed sub-agent calls.
- `raw_notes`: raw search and model traces from researcher agents.

`researcher_agent` accepts:

- `research_topic`: the standalone topic to investigate.
- `researcher_messages`: the researcher message history, usually a single human
  message containing the research topic.

It returns:

- `compressed_research`: concise findings for the supervisor.
- `raw_notes`: detailed trace material for auditing or later synthesis.

## Evaluate

Run the LangSmith evaluation script for research-brief quality checks:

```bash
uv run python src/deep_research/laj_evaluator.py
```

The evaluator focuses on whether generated briefs preserve user criteria and
avoid unsupported assumptions.
