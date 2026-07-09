"""
Full Multi-Agent Research System

This module integrates all components of the research system:
- User clarification and scoping
- Research brief generation  
- Multi-agent research coordination
- Final report generation

The system orchestrates the complete research workflow from initial user
input through final report delivery.
"""

import os

from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import SecretStr

from langchain.chat_models import init_chat_model

from deep_research.research_agent_scope import clarify_with_user, write_research_brief
from deep_research.research_agents_supervisor import supervisor_agent
from deep_research.schemas_scope import AgentInputState, AgentState
from deep_research.utils import get_today_str
from deep_research.prompts import final_report_generation_prompt

load_dotenv()
api_key = os.getenv('ARK_API_KEY')
if not api_key:
    raise ValueError("ARK_API_KEY is not set in the environment variables.")

# ===== CONFIGRATION =====

writer_model = init_chat_model(model="glm-5-2-260617", #"glm-4-7-251222",
                model_provider="openai",
                base_url='https://ark.cn-beijing.volces.com/api/v3',
                api_key=SecretStr(api_key),
                max_tokens=64000,
                temperature=0)

# ===== FINAL REPORT GENERATION =====

async def final_report_generation(state: AgentState):
    """
    Final report generation node.
    
    Synthesizes all research findings into a comprehensive final report
    """
    notes = state.get("notes", [])
    
    findings = "\n".join(notes)

    final_report_prompt = final_report_generation_prompt.format(
        research_brief=state.get("research_brief", ""),
        findings=findings,
        date=get_today_str()
    )
    
    final_report = await writer_model.ainvoke([HumanMessage(content=final_report_prompt)])
    
    return {
        "final_report": final_report.content, 
        "messages": ["Here is the final report: " + str(final_report.content)],
    }

# ===== GRAPH CONSTRUCTION =====

# Build the overall workflow
deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)

# Add workflow nodes
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_node("supervisor_subgraph", supervisor_agent)
deep_researcher_builder.add_node("final_report_generation", final_report_generation)

# Add workflow edges
deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", "supervisor_subgraph")
deep_researcher_builder.add_edge("supervisor_subgraph", "final_report_generation")
deep_researcher_builder.add_edge("final_report_generation", END)

# Compile the full workflow
full_agent = deep_researcher_builder.compile()
