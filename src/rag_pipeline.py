"""
rag_pipeline.py
===============
Phase 2 - Document Ingestion & Hybrid Retrieval.

This module handles the loading of HR policy PDFs, chunking them into
meaningful segments, and implementing a high-precision two-stage 
retrieval process (Vector Search + Cross-Encoder Reranking).

Dependencies:
    pip install pypdf sentence-transformers
"""

import logging
import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ===========================================================================
# 1. Document Ingestion
# ===========================================================================

def ingest_documents(pdf_paths: List[str], vector_store):
    """
    Loads, chunks, and inserts PDF documents into the persistent ChromaDB.

    Args:
        pdf_paths: List of absolute or relative paths to policy PDFs.
        vector_store: The Chroma vector store instance from Phase 1.
    """
    logger.info("Starting document ingestion for %d files...", len(pdf_paths))
    
    # Define the splitter as per requirements
    # Priority: \n\n (paragraphs), \n (lines), " " (words)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    all_chunks = []
    
    for path in pdf_paths:
        if not os.path.exists(path):
            logger.warning("File not found: %s. Skipping.", path)
            continue
            
        logger.info("Loading PDF: %s", os.path.basename(path))
        loader = PyPDFLoader(path)
        docs = loader.load()
        
        # Metadata is automatically carried over from loader (source, page)
        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)
        
    if all_chunks:
        logger.info("Inserting %d chunks into ChromaDB...", len(all_chunks))
        vector_store.add_documents(all_chunks)
        logger.info("Ingestion complete. ✔")
    else:
        logger.warning("No documents were processed.")


# ===========================================================================
# 2. Hybrid Retrieval (Vector Recall + Cross-Encoder Rerank)
# ===========================================================================

def hybrid_retrieve(query: str, vector_store, top_k: int = 3):
    """
    Executes a two-stage hybrid retrieval process:
    1. Semantic Search: Recall top 10 candidates from ChromaDB.
    2. Reranking: Use a Cross-Encoder to score candidates and return top K.

    Args:
        query: The user's HR-related question.
        vector_store: The Chroma vector store instance.
        top_k: Number of final refined contexts to return.

    Returns:
        List of refined document chunks.
    """
    logger.info("Executing hybrid retrieval for: '%s'", query)
    
    # --- Stage 1: Vector Recall (Top 10) ---
    # We recall more than we need so the reranker has a good pool to pick from.
    initial_recall_k = 10
    candidates = vector_store.similarity_search(query, k=initial_recall_k)
    
    if not candidates:
        logger.warning("No candidates found in vector search.")
        return []

    # --- Stage 2: Cross-Encoder Reranking ---
    # Use a lightweight but powerful reranker
    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device = os.getenv("EMBEDDING_DEVICE", "cuda") # Reuse Phase 1 device config
    
    logger.info("Initialising Cross-Encoder reranker (%s) on %s...", model_name, device)
    reranker = CrossEncoder(model_name, device=device)
    
    # Prepare pairs for scoring: (Query, Chunk_Content)
    pairs = [[query, doc.page_content] for doc in candidates]
    
    # Get relevance scores
    scores = reranker.predict(pairs)
    
    # Sort candidates by score in descending order
    # Zip docs with their scores, sort, and extract docs
    scored_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    
    # Return the top K
    refined_context = [doc for doc, score in scored_docs[:top_k]]
    
    logger.info("Hybrid retrieval complete. Returned top %d chunks. ✔", len(refined_context))
    return refined_context


# ===========================================================================
# Execution Script (Test)
# ===========================================================================

if __name__ == "__main__":
    from core_infrastructure import get_embeddings, get_vector_store
    
    # 1. Setup Infra
    print("\n--- Phase 2: RAG Pipeline Initialization ---")
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    
    # 2. Define Policy Paths
    policy_dir = "data"
    policies = [
        os.path.join(policy_dir, "policy_01_annual_leave.pdf"),
        os.path.join(policy_dir, "policy_02_remote_work.pdf"),
        os.path.join(policy_dir, "policy_03_performance_review.pdf"),
        os.path.join(policy_dir, "policy_04_code_of_conduct.pdf"),
        os.path.join(policy_dir, "policy_05_training_development.pdf")
    ]
    
    # 3. Optional Ingestion (Check if DB is empty first)
    if vector_store._collection.count() == 0:
        print("\n--- Ingesting Documents ---")
        ingest_documents(policies, vector_store)
    else:
        print(f"\n--- Vector store already contains {vector_store._collection.count()} chunks. Skipping ingestion. ---")
        
    # 4. Test Hybrid Retrieval
    print("\n--- Testing Hybrid Retrieval ---")
    test_query = "What is the policy for annual leave carry-over?"
    results = hybrid_retrieve(test_query, vector_store)
    
    for i, doc in enumerate(results):
        print(f"\n[Chunk {i+1}] (Source: {doc.metadata.get('source')})")
        print(f"Content: {doc.page_content[:200]}...")
