"""
sql_tool.py
===========
Phase 3 - Structured Data Tool (Text-to-SQL).

This module allows the agent to answer quantitative questions about employees
by converting natural language to SQLite queries and executing them against
 a local employees.db database.

Dependencies:
    pip install pandas
"""

import logging
import os
import re
import sqlite3
from typing import Optional

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from core_infrastructure import get_llm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration & Schema
# ---------------------------------------------------------------------------
DB_PATH = "employees.db"
TABLE_NAME = "employees"

SCHEMA_DESCRIPTION = """
Table: employees
Columns:
  - employee_id (TEXT): Unique identifier (e.g., EMP101)
  - full_name (TEXT): Employee's complete name
  - department (TEXT): Department name
  - grade_level (TEXT): Corporate grade (L1-L10)
  - hire_date (TEXT): Date of joining
  - annual_leave_days (INTEGER): Total entitlement
  - leave_taken (INTEGER): Days used
  - leave_balance (INTEGER): Remaining days
  - remote_model (TEXT): Arrangement
  - manager (TEXT): Supervisor name
  - performance_rating_2024 (INTEGER): 2024 rating (1-5)
  - training_budget_sar (INTEGER): Budget
  - training_spent_sar (INTEGER): Spent
  - employment_status (TEXT): Status
"""

# ===========================================================================
# 1. Database Initialization
# ===========================================================================

def init_sqlite_db(csv_path="data/employees.csv", db_path=DB_PATH):
    if not os.path.exists(csv_path):
        logger.error("CSV file not found: %s", csv_path)
        return False

    try:
        df = pd.read_csv(csv_path)
        conn = sqlite3.connect(db_path)
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
        conn.close()
        logger.info("Database initialized at %s.", db_path)
        return True
    except Exception as e:
        logger.error("Failed to initialize database: %s", e)
        return False


# ===========================================================================
# 2. SQL Tool Function
# ===========================================================================

def query_employee_db(employee_id: str, question: str) -> str:
    llm = get_llm()
    
    system_prompt = f"""
You are a precision SQL assistant for HR. Translate the question into a valid SQLite query.
{SCHEMA_DESCRIPTION}

CRITICAL RULES:
1. Output ONLY the SQL. No markdown, no backticks, no explanations.
2. The query MUST start with 'SELECT'.
3. You MUST include: WHERE employee_id = '{employee_id}'
4. Use standard SQLite syntax.
"""

    def get_sql_from_llm(err_msg: Optional[str] = None):
        user_prompt = question
        if err_msg:
            user_prompt = f"The previous query failed with: {err_msg}. Provide the FULL corrected SQLite query for: {question}"
        
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]).content
        
        # Clean up response: remove markdown code blocks if present
        clean_sql = str(response).strip()
        clean_sql = re.sub(r"```sql|```", "", clean_sql).strip()
        
        # If it doesn't start with SELECT, try to find it
        if not clean_sql.upper().startswith("SELECT"):
            match = re.search(r"(SELECT.*)", clean_sql, re.IGNORECASE | re.DOTALL)
            if match:
                clean_sql = match.group(1).strip()
        
        return clean_sql

    sql_query = get_sql_from_llm()
    logger.info("SQL Query: %s", sql_query)

    result = None
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql_query)
        result = cursor.fetchone()
        conn.close()
    except sqlite3.OperationalError as e:
        error_msg = str(e).lower()
        logger.warning("SQL execution failed: %s", error_msg)
        
        # --- Error Taxonomy (Predefined Rules) ---
        taxonomy_feedback = ""
        if "no such column" in error_msg:
            taxonomy_feedback = f"ERROR TAXONOMY [Hallucination]: You used a column that does not exist. Please check the provided DDL schema and rewrite the query using ONLY valid columns. Raw error: {error_msg}"
        elif "syntax error" in error_msg:
            taxonomy_feedback = f"ERROR TAXONOMY [Syntax]: Your SQL statement has invalid SQLite syntax. Please correct it. Raw error: {error_msg}"
        elif "no such table" in error_msg:
            taxonomy_feedback = f"ERROR TAXONOMY [Hallucination]: You queried a non-existent table. You MUST ONLY use the 'employees' table. Raw error: {error_msg}"
        else:
            # --- Fallback to 'Lighter' LLM for unknown errors ---
            logger.info("Unknown error encountered. Falling back to diagnostic LLM to explain the error.")
            diagnostic_prompt = f"""
            You are a senior Database Administrator. A junior developer tried to run an SQLite query against the 'employees' table and got this error:
            "{error_msg}"
            
            Briefly explain what this error means and give a 1-sentence instruction on how to fix it so they can try again. Do not provide the SQL, just the instruction.
            """
            diagnostic_feedback = llm.invoke([HumanMessage(content=diagnostic_prompt)]).content
            taxonomy_feedback = f"ERROR TAXONOMY [Diagnostic LLM]: The previous query failed. The DBA provided this feedback: {diagnostic_feedback}"
            
        logger.info("Applying self-correction feedback: %s", taxonomy_feedback)
        sql_query = get_sql_from_llm(err_msg=taxonomy_feedback)
        logger.info("Retried SQL: %s", sql_query)
        
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute(sql_query)
            result = cursor.fetchone()
            conn.close()
        except Exception as final_e:
            logger.error("Final execution failure: %s", final_e)
            return f"Error executing database query: {final_e}"
    except Exception as general_e:
        logger.error("Unexpected failure: %s", general_e)
        return f"Unexpected database error: {general_e}"

    if result is None:
        return f"No records found for employee ID {employee_id}."

    # Final NL formatting
    format_prompt = f"Convert this database result into a natural language answer for the question: '{question}'. Result: {result}"
    return llm.invoke([HumanMessage(content=format_prompt)]).content


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_sqlite_db()
    
    test_id = "EMP101"
    test_q = "How much is my remaining leave balance?"
    print(f"\nFinal Answer: {query_employee_db(test_id, test_q)}")
