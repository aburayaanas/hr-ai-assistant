"""
core_infrastructure.py
======================
Phase 1 - Foundational local infrastructure for the HR AI Assistant.
Stack: LM Studio + BGE Embeddings + ChromaDB + LangGraph (Agentic Workflow).

This module provides factory functions for the core components and defines
the foundational State for LangGraph-based iterations.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

# ---------------------------------------------------------------------------
# Logging & Environment
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=_env_path, override=False)
logger.info("Environment loaded from: %s", _env_path)


# ---------------------------------------------------------------------------
# State Definition (The "LangGraph" part)
# ---------------------------------------------------------------------------

from typing import Optional #noqa

class AgentState(TypedDict):
    """
    Represents the state of our HR assistant during a query session.
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    employee_id: Optional[str]
    plan: list[str]
    completed_tasks: list[str]
    sources: list[str]
    iteration_count: int
    is_sufficient: bool


# ===========================================================================
# 1. LLM Client
# ===========================================================================

def get_llm():
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError("langchain-openai is not installed.")

    return ChatOpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.getenv("LLM_API_KEY", "lm-studio"),
        model=os.getenv("LLM_MODEL_NAME", "local-model"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "2048")),
        timeout=int(os.getenv("LLM_REQUEST_TIMEOUT", "120")),
        max_retries=0,
    )


# ===========================================================================
# 2. Embedding Model
# ===========================================================================

def get_embeddings():
    try:
        # Note: In recent LangChain versions, BGE-specific embeddings are in community
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings
    except ImportError:
        try:
            # Fallback to general HuggingFaceEmbeddings if BGE-specific is missing
            from langchain_huggingface import HuggingFaceEmbeddings as HuggingFaceBgeEmbeddings
        except ImportError:
            raise ImportError(
                "Could not find a suitable HuggingFace embedding class. "
                "Please run: pip install langchain-huggingface langchain-community sentence-transformers"
            )

    model_name = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    device = os.getenv("EMBEDDING_DEVICE", "cuda")
    
    # Auto-fallback for CPU if CUDA requested but unavailable
    if device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                logger.warning("CUDA not available. Falling back to CPU.")
                device = "cpu"
        except ImportError:
            pass

    return HuggingFaceBgeEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
        query_instruction=os.getenv("EMBEDDING_QUERY_INSTRUCTION", "Represent this sentence for searching relevant passages:")
    )


# ===========================================================================
# 3. Vector Store
# ===========================================================================

def get_vector_store(embeddings=None):
    try:
        import chromadb
        from langchain_chroma import Chroma
    except ImportError:
        raise ImportError("chromadb or langchain-chroma is not installed.")

    if embeddings is None:
        embeddings = get_embeddings()

    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    collection_name = os.getenv("CHROMA_COLLECTION_NAME", "hr_documents")

    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    return Chroma(
        client=chroma_client,
        collection_name=collection_name,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )


if __name__ == "__main__":
    print("--- HR AI Assistant (LangGraph Stack) Infrastructure Test ---")
    try:
        emb = get_embeddings()
        print("Embeddings  : OK")
        vs = get_vector_store(emb)
        print("Vector Store: OK")
        llm = get_llm()
        print("LLM Client  : OK")
        
        # Verify LangGraph types are available
        from langgraph.graph import StateGraph  #noqa
        print("LangGraph   : OK")
        
    except Exception as e:
        print(f"Error: {e}")
