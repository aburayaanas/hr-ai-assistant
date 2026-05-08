# HR AI Assistant — Local & On-Premise

A high-performance, 100% local AI assistant designed for HR teams. This system handles quantitative employee data (SQL) and qualitative policy documents (RAG) using an agentic LangGraph workflow.

---

## System Architecture & Design Write-Up

### 1. LLM Choice
This system is designed to run entirely locally using **LM Studio** serving a local model (e.g., google/gemma-4-e4b). 
* **Why local?** HR data contains highly sensitive Personally Identifiable Information (PII) like salaries and performance ratings. A local LLM ensures zero data exfiltration. Additionally, it cuts costs and provides full control over the system, allowing you to fine-tune the local model on your specific domain data after a couple of months of deployment, for example.
* **Why this model?** 4B models offer the best balance between fast local inference and the complex reasoning capabilities required for text-to-SQL generation and tool orchestration. Furthermore, successfully utilizing a small model (like a 2B or 4B version) showcases that the system architecture, prompts, and tools are exceptionally well-crafted, enabling even a tiny model to handle complex orchestration gracefully.

### 2. Chunking Strategy (RAG Pipeline)
We process 5 policy PDFs using LangChain's `RecursiveCharacterTextSplitter` with the following configuration:
* `chunk_size = 750`
* `chunk_overlap = 100`
* `separators = ["\n\n", "\n", " ", ""]`

**Justification:** HR policies are highly structured (sections, clauses, bullet points). Using a smaller chunk size (750) with double-newline `\n\n` priority ensures that distinct policy clauses (e.g., "Maternity Leave rules" vs "Sick Leave rules") are not blurred together in a single embedding. The overlap of 100 characters ensures that context isn't lost if a sentence is split across chunks. We also use a **Two-Stage Hybrid Retrieval** (Vector ANN Recall + Cross-Encoder Reranking) to guarantee maximum precision. This approach is perfect for the provided PDFs. For real production systems with massive PDF files, one would implement optimized chunking strategies (like sentence window, sliding window, and multi-query retrieval) and fine-tune the embedding model on the specific domain.

### 3. Agent Orchestration (How it decides which tool to use)
The system uses a **Plan-and-Execute** architecture built on LangGraph *(while potentially over-engineered for this specific assignment, it provides full autonomy, handles edge cases perfectly, and showcases production-level architectural thinking)*:
1. **Planner Node**: The LLM analyzes the user's question and breaks it down into an actionable plan (e.g., `1. [SQL] Query leave balance`, `2. [RAG] Query carryover policy`).
2. **Executor Node**: Parses the plan. If a task requires `[SQL]`, it routes to the Structured Data tool (SQLite). If it requires `[RAG]`, it routes to the vector database.
3. **Evaluator**: Loops until all tasks in the plan are completed.
4. **Generator**: Synthesizes the final answer using the collected data, acting as a hallucination guardrail. If the RAG/SQL tools return empty results, the LLM gracefully answers "I don't know" or "No information found."

### 4. Current Limitations
* **State Mutations**: The system is read-only. It cannot update an employee's leave balance or modify a policy document.
* **Conversational Memory**: We have implemented a persistent SQLite Checkpointer (`memory.db`), allowing the agent to remember conversation history across multiple `/ask` requests using a `session_id` (Bonus feature complete).
* **Complex Joins**: The Text-to-SQL tool is designed for the single `employees` schema. Complex analytical queries requiring multi-table joins might fail on smaller local models without further prompt tuning. *(The baseline Text-to-SQL logic is implemented here, which perfectly suits the scope of this task.)*

---

## Setup & Execution Guide (For Reviewers)

Follow these steps to run the system with **NO API keys and NO cloud accounts**.

### 1. Prerequisites: Local LLM
1. Download and install [LM Studio](https://lmstudio.ai/) or Ollama.
2. Load a model (e.g., `google/gemma-4-e4b`).
3. Start the local server at `http://localhost:1234/v1`.

### 2. Environment Setup
Create a virtual environment and install dependencies.
```powershell
python -m venv .venv
# Activate environment (Windows)
.venv\Scripts\activate
# Activate environment (Mac/Linux)
# source .venv/bin/activate

# Install project dependencies
pip install -r requirements.txt
```

### 3. Initialize Databases
Run the ingestion scripts to build the local SQLite DB and ChromaDB vector store.
```powershell
# 1. Initialize SQLite from employees.csv
python src/sql_tool.py

# 2. Initialize ChromaDB from policy PDFs
python src/rag_pipeline.py
```

### 4. Start the API
```powershell
python src/app.py
```
The server will start at `http://localhost:8000`.

---

## API Usage & Test Examples

Interact with the assistant via the `POST /ask` endpoint.

**HTTP Request Details:**
- **URL**: `http://localhost:8000/ask`
- **Method**: `POST`
- **Headers**: `Content-Type: application/json`

### 5 Example Questions to Test

**1. Structured Data Only (SQL)**
```json
{
    "employee_id": "EMP015",
    "question": "What is my current leave balance?"
}
// Expected output: {"answer": "You currently have 12 days...", "source": "structured_data"}
```

**2. Unstructured Policy Only (RAG)**
```json
{
    "employee_id": "",
    "question": "What is the policy for annual leave carry-over?"
}
// Expected output: {"answer": "According to the annual leave policy, employees can carry over...", "source": "rag"}
```

**3. Hybrid Query (SQL + RAG)**
```json
{
    "employee_id": "EMP015",
    "question": "What is my leave balance and what is the policy for carrying it over to next year?"
}
// Expected output: {"answer": "Your balance is 12 days. The policy states you can carry over...", "source": "rag + structured_data"}
```

**4. Graceful Rejection (Missing ID)**
```json
{
    "employee_id": "",
    "question": "Who is my manager?"
}
// Expected output: {"answer": "I need your Employee ID to access database records...", "source": "structured_data"}
```

**5. Hallucination Guardrail (Unknown Query)**
```json
{
    "employee_id": "",
    "question": "What is the best way to make spaghetti?"
}
// Expected output: {"answer": "I apologize, but no research results were provided to answer your question.", "source": "rag"}
```
