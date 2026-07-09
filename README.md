# Deep Research

A compact LangGraph learning and experimentation project based on the LangChain
Academy "Deep Research with LangGraph" workflow. It explores how to build a
multi-step deep-research system that can clarify user intent, turn conversations
into structured research briefs, coordinate parallel sub-agent research, compress
web findings into reusable notes, and synthesize those notes into a final report.

The project exposes both an end-to-end graph and smaller component graphs for
debugging or experimentation.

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
4. `full_agent` runs the complete workflow.
   - It clarifies the request, writes the research brief, runs the supervisor
     subgraph, and generates `final_report` from the collected notes.

## Full Agent Flow

`full_agent` is the end-to-end graph defined in
`src/deep_research/research_agent_full.py`. It composes the scoping nodes, the
supervisor subgraph, and the final report writer:

```mermaid
flowchart TD
    Start([START]) --> Clarify[clarify_with_user]

    Clarify -->|needs clarification| EndClarify([END])
    Clarify -->|specific enough| Brief[write_research_brief]

    Brief --> Supervisor[supervisor_subgraph]
    Supervisor --> Report[final_report_generation]
    Report --> End([END])

    subgraph SupervisorSubgraph[supervisor_agent subgraph]
        S1[supervisor] --> S2[supervisor_tools]
        S2 -->|think_tool / ConductResearch results| S1
        S2 -->|ResearchComplete / max iterations / no tool calls| SEnd([subgraph END])
    end

    Supervisor -. runs .-> SupervisorSubgraph
```

When clarification is required, the graph stops after `clarify_with_user` and
returns a question in `messages`. Otherwise, it continues through research and
report generation.

## State Flow

`full_agent` starts with only user `messages`. Each stage adds fields to the
same LangGraph state until the final report is produced:

```mermaid
flowchart LR
    Input["Input state<br/>messages"] --> ClarifyState["clarify_with_user<br/>messages += clarification or verification"]

    ClarifyState -->|needs clarification| ClarifyEnd["End state<br/>messages"]

    ClarifyState -->|specific enough| BriefState["write_research_brief<br/>research_brief<br/>supervisor_messages"]

    BriefState --> SupervisorState["supervisor_subgraph<br/>notes<br/>raw_notes<br/>supervisor_messages"]

    SupervisorState --> ReportState["final_report_generation<br/>final_report<br/>messages += final report"]

    ReportState --> Final["Final state<br/>messages<br/>research_brief<br/>supervisor_messages<br/>notes<br/>raw_notes<br/>final_report"]
```

The most important state handoffs are:

- `messages` drives clarification and brief generation.
- `research_brief` is the canonical research instruction for the supervisor.
- `supervisor_messages` carries the supervisor's planning and tool-call history.
- `notes` contains compressed findings returned by researcher sub-agents.
- `raw_notes` keeps detailed search and model traces for auditing.
- `final_report` is generated from `research_brief` plus `notes`.

## Graphs

The LangGraph development server exposes:

- `scope_research`: `src/deep_research/research_agent_scope.py:scope_research`
- `supervisor_agent`: `src/deep_research/research_agents_supervisor.py:supervisor_agent`
- `researcher_agent`: `src/deep_research/research_agent.py:researcher_agent`
- `full_agent`: `src/deep_research/research_agent_full.py:full_agent`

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

- `doubao-seed-1-8` for scoping and researcher tool use.
- `glm-5-2` for research compression, supervisor coordination, and final report writing.

## Run

Start the LangGraph development server:

```bash
uv run langgraph dev
```

For normal use, run `full_agent` with LangGraph `messages`:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Research the current state of open-source browser automation agents and compare the most practical options for a small engineering team."
    }
  ]
}
```

If the request is underspecified, the graph ends with a clarification question
in `messages`. If the request is specific enough, it returns a `research_brief`,
collected `notes` and `raw_notes`, and a generated `final_report`.

You can also run the component graphs directly:

- Run `scope_research` first to inspect clarification and brief generation.
- Pass `research_brief` and `supervisor_messages` into `supervisor_agent` to
  collect research notes without final report synthesis.
- Run `researcher_agent` directly for one focused research topic.

## State Shape

`full_agent` accepts:

- `messages`: user conversation history.

It may return:

- `messages`: clarification, verification, and final report messages.
- `research_brief`: the structured brief generated from the conversation.
- `supervisor_messages`: the supervisor coordination history.
- `notes`: compressed findings extracted from completed sub-agent calls.
- `raw_notes`: raw search and model traces from researcher agents.
- `final_report`: synthesized final answer.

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
