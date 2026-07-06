import json
import os
from typing import cast
import uuid
from dotenv import load_dotenv
from pydantic import SecretStr

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langsmith import Client

from deep_research.prompts import BRIEF_CRITERIA_PROMPT, BRIEF_HALLUCINATION_PROMPT
from deep_research.schemas_scope import AgentInputState, Criteria, NoAssumptions
from deep_research.research_agent_scope import scope_research

load_dotenv()

api_key = os.getenv('ARK_API_KEY')

# Check if contains the required success criteria
def evaluate_success_criteria(outputs: dict, reference_outputs: dict):
    """
    Evaluate whether the research brief captures all required success criteria.
    
    This function evaluates each criterion individually to provide focused assessment
    and detailed reasoning for each evaluation decision.
    
    Args:
        outputs: Dictionary containing the research brief to evaluate
        reference_outputs: Dictionary containing the list of success criteria
        
    Returns:
        Dict with evaluation results including score (0.0 to 1.0)
    """
    research_brief = outputs.get("research_brief", "")
    success_criteria = reference_outputs["criteria"]

    if not research_brief:
        return {
            "key": "success_criteria_score",
            "score": 0.0,
            "comment": "No research_brief was returned by the target. The graph may have ended after asking for clarification.",
        }

    # Initialize model
    if not api_key:
        raise ValueError("ARK_API_KEY is not set in the environment variables.")

    model = init_chat_model(model="doubao-seed-1-8-251228",
                model_provider="openai",
                base_url='https://ark.cn-beijing.volces.com/api/v3',
                api_key=SecretStr(api_key),
                temperature=0)
    structured_output_model = model.with_structured_output(Criteria)

    # Run evals
    responses_any = structured_output_model.batch([
        [
            HumanMessage(
                content=BRIEF_CRITERIA_PROMPT.format(
                    research_brief=research_brief,
                    criterion=criterion
                )
            )
        ] 
        for criterion in success_criteria])
    
    if not all(isinstance(r, Criteria) for r in responses_any):
        raise ValueError("Model response is not of type Criteria.")
    responses = cast(list[Criteria], responses_any)
    
    # Ensure the criteria_text field is populated correctly
    individual_evaluations = [
        Criteria(
            reasoning=response.reasoning,
            criteria_text=criterion,
            is_captured=response.is_captured
        )
        for criterion, response in zip(success_criteria, responses)
    ]
    
    # Calculate overall score as percentage of captured criteria
    captured_count = sum(1 for eval_result in individual_evaluations if eval_result.is_captured)
    total_count = len(individual_evaluations)

    return {
        "key": "success_criteria_score", 
        "score": captured_count / total_count if total_count > 0 else 0.0,
        "comment": json.dumps(
            {
                "individual_evaluations": [
                    {
                        "criteria": eval_result.criteria_text,
                        "captured": eval_result.is_captured,
                        "reasoning": eval_result.reasoning
                    }
                    for eval_result in individual_evaluations
                ]
            },
            ensure_ascii=False,
        ),
    }

# Check if there is no assumption in the research brief
def evaluate_no_assumptions(outputs: dict, reference_outputs: dict):
    """
    Evaluate whether the research brief avoids making unwarranted assumptions.
    
    This evaluator checks that the research brief only includes information
    and requirements that were explicitly provided by the user, without
    making assumptions about unstated preferences or requirements.
    
    Args:
        outputs: Dictionary containing the research brief to evaluate
        reference_outputs: Dictionary containing the success criteria for reference
        
    Returns:
        Dict with evaluation results including boolean score and detailed reasoning
    """
    research_brief = outputs["research_brief"]
    success_criteria = reference_outputs["criteria"]

    if not research_brief:
        return {
            "key": "success_criteria_score",
            "score": 0.0,
            "comment": "No research_brief was returned by the target. The graph may have ended after asking for clarification.",
        }

    # Initialize model
    if not api_key:
        raise ValueError("ARK_API_KEY is not set in the environment variables.")

    model = init_chat_model(model="doubao-seed-1-8-251228",
                model_provider="openai",
                base_url='https://ark.cn-beijing.volces.com/api/v3',
                api_key=SecretStr(api_key),
                temperature=0)
    structured_output_model = model.with_structured_output(NoAssumptions)

    response = structured_output_model.invoke([
        HumanMessage(
            content=BRIEF_HALLUCINATION_PROMPT.format(
            research_brief=research_brief, 
            success_criteria=str(success_criteria))
        )
    ])
    if not isinstance(response, NoAssumptions):
        raise ValueError("Model response is not of type NoAssumptions.")
    
    return {
        "key": "no_assumptions_score", 
        "score": response.no_assumptions,
        "comment": json.dumps(
            {
                "reasoning": response.reasoning
            },
            ensure_ascii=False,
        ),
    }

# Initialize the LangSmith client
langsmith_client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))

dataset_name = "deep_research_scoping"

def target_func(inputs: dict):
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid.uuid4())}}
    input_state = cast(AgentInputState, inputs)
    result = scope_research.invoke(input_state, config=config)
    return {
        "research_brief": result.get("research_brief", ""),
    }

langsmith_client.evaluate(
    target_func,
    data=dataset_name,
    evaluators=[evaluate_success_criteria, evaluate_no_assumptions],
    experiment_prefix="Deep Research Scoping",
)
