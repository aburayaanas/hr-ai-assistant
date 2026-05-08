"""
agent_workflow.py
=================
Iterative HR Assistant Workflow using LangGraph.

This module uses a Plan-and-Execute pattern to handle complex queries
that may require multiple steps (e.g., querying both SQL and RAG).
"""

import logging
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage #noqa: F401
from langgraph.graph import END, START, StateGraph

from core_infrastructure import AgentState, get_llm, get_vector_store
from rag_pipeline import hybrid_retrieve
from sql_tool import query_employee_db

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def planner_node(state: AgentState):
    """
    Takes the user query and generates a step-by-step plan.
    """
    llm = get_llm()
    query = state["messages"][-1].content # Latest query
    
    prompt = f"""
You are an HR Assistant Planner. Break down the following user query into a simple list of tasks.
Available Tools:
- [SQL]: Use this for specific employee data (leave balance, salary, manager, rating).
- [RAG]: Use this for general company policies, rules, or procedures.

Query: "{query}"

Output the plan strictly as a numbered list where each line starts with the tool name in brackets.
Example:
1. [SQL] Get the employee's current leave balance.
2. [RAG] Find the policy for carrying over leave to the next year.

Output ONLY the numbered list. No other text. If the user is just saying hello or asking a conversational question that doesn't need data, output an empty string.
"""
    response = llm.invoke([HumanMessage(content=prompt)]).content.strip()
    
    # Parse the plan into a list of strings
    plan = [line.strip() for line in response.split('\n') if line.strip() and line[0].isdigit()]
    logger.info(f"Generated Plan: {plan}")
    
    return {"plan": plan, "completed_tasks": [], "sources": []}


def executor_node(state: AgentState):
    """
    Pops the first task from the plan, executes it, and stores the result.
    """
    plan = list(state.get("plan", []))
    completed_tasks = list(state.get("completed_tasks", []))
    sources = list(state.get("sources", []))
    employee_id = state.get("employee_id")
    
    if not plan:
        return {}
        
    current_task = plan.pop(0)
    logger.info(f"Executing Task: {current_task} for Employee: {employee_id}")
    
    result = ""
    # Simple rule-based routing for the task
    if "[SQL]" in current_task.upper():
        logger.info("Routing task to SQL tool")
        sources.append("structured_data")
        if not employee_id:
            result = "Error: Employee ID is required to query personal database records. Please provide your employee ID."
        else:
            result = query_employee_db(employee_id, current_task)
    elif "[RAG]" in current_task.upper():
        logger.info("Routing task to RAG tool")
        sources.append("rag")
        vector_store = get_vector_store()
        chunks = hybrid_retrieve(current_task, vector_store)
        result = "\n\n".join([c.page_content for c in chunks])
    else:
        # Fallback
        result = "Task type unknown. Skipped."
        
    # Store result
    completed_tasks.append(f"Task: {current_task}\nResult: {result}\n")
    
    return {"plan": plan, "completed_tasks": completed_tasks, "sources": sources}


def generate_node(state: AgentState):
    """
    Synthesizes the final answer using all completed tasks.
    """
    llm = get_llm()
    query = state["messages"][-1].content
    completed_tasks = state.get("completed_tasks", [])
    
    context = "\n---\n".join(completed_tasks)
    
    prompt = f"""
You are a helpful HR Assistant. 

If the user's query is a simple greeting or conversational pleasantry (like "hi", "hello", "how are you"), you may respond naturally and politely.
However, for any HR-related questions, you MUST answer using ONLY the provided research results. Do not make up information. If the research results do not contain the answer to an HR question, you must say "I don't know" or that the information is not available.

User Query: {query}

Research Results:
{context}
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Conditional Edges
# ---------------------------------------------------------------------------

def check_plan_status(state: AgentState) -> Literal["executor", "generate"]:
    """
    Evaluator: Checks if the plan is empty.
    """
    plan = state.get("plan", [])
    if len(plan) > 0:
        return "executor"
    return "generate"


import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# ---------------------------------------------------------------------------
# Graph Construction
# ---------------------------------------------------------------------------

def create_hr_assistant_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")
    
    workflow.add_conditional_edges(
        "executor",
        check_plan_status,
        {
            "executor": "executor",
            "generate": "generate"
        }
    )
    
    workflow.add_edge("generate", END)

    # Initialize persistent memory
    memory_conn = sqlite3.connect("memory.db", check_same_thread=False)
    memory = SqliteSaver(memory_conn)

    return workflow.compile(checkpointer=memory)


if __name__ == "__main__":
    app = create_hr_assistant_graph()
    
    print("\n--- Testing Plan-and-Execute Path ---")
    initial_state = {
        "messages": [HumanMessage(content="What is my current leave balance and what is the policy for carrying it over?")],
        "employee_id": "EMP101",
        "plan": [],
        "completed_tasks": [],
        "iteration_count": 0,
        "is_sufficient": False
    }
    
    for event in app.stream(initial_state):
        print(event)
