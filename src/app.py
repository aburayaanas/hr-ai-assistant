"""
app.py
======
FastAPI server for the HR AI Assistant.
Provides a single endpoint to chat with the LangGraph agent.
"""

import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from langchain_core.messages import HumanMessage
from agent_workflow import create_hr_assistant_graph

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Graph
agent_app = create_hr_assistant_graph()

app = FastAPI(title="HR AI Assistant API")

class AskRequest(BaseModel):
    question: str
    employee_id: Optional[str] = None
    session_id: Optional[str] = None

class AskResponse(BaseModel):
    answer: str
    source: str

@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    try:
        logger.info(f"Received query: {request.question} for ID: {request.employee_id}")
        
        # Invoke the LangGraph agent
        initial_state = {
            "messages": [HumanMessage(content=request.question)],
            "employee_id": request.employee_id,
            "plan": [],
            "completed_tasks": [],
            "sources": [],
            "iteration_count": 0,
            "is_sufficient": False
        }
        
        # Define thread ID for persistent memory
        thread_id = request.session_id or request.employee_id or "default_guest_session"
        config = {"configurable": {"thread_id": thread_id}}
        
        # Run the graph
        result = agent_app.invoke(initial_state, config=config)
        
        # The final response is the last message in the state
        final_message = result["messages"][-1].content
        
        # Determine source
        sources_used = result.get("sources", [])
        if "rag" in sources_used and "structured_data" in sources_used:
            final_source = "rag + structured_data"
        elif "rag" in sources_used:
            final_source = "rag"
        elif "structured_data" in sources_used:
            final_source = "structured_data"
        else:
            final_source = "unknown"
            
        return AskResponse(answer=final_message, source=final_source)

        
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
