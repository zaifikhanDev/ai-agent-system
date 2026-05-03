"""
automation/engine.py
─────────────────────
Central automation orchestrator.

Each workflow is a named async function that:
  1. Accepts a standard context dict
  2. Returns a structured result dict

The engine routes incoming tasks → correct workflow → result.
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

from loguru import logger

from agent.core import agent
from agent.prompts import (
    EMAIL_PROCESSING_PROMPT,
    REPORT_GENERATION_PROMPT,
    SUMMARISE_PROMPT,
)
from config.settings import get_settings

settings = get_settings()


# Simple DataFrame replacement for environments without pandas
class SimpleDataFrame:
    """Simple DataFrame-like class for basic operations."""

    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data
        self.columns = list(data[0].keys()) if data else []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self.data]
        return self.data[key]

    def to_csv(self, path: str, index=False):
        """Save to CSV."""
        with open(path, 'w', newline='', encoding='utf-8') as f:
            if self.data:
                writer = csv.DictWriter(f, fieldnames=self.columns)
                writer.writeheader()
                writer.writerows(self.data)

    @classmethod
    def read_csv(cls, path: str) -> 'SimpleDataFrame':
        """Read from CSV."""
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        return cls(data)


class WorkflowType(str, Enum):
    EMAIL_PROCESSING = "email_processing"
    REPORT_GENERATION = "report_generation"
    LEAD_EXTRACTION = "lead_extraction"
    DATA_ANALYSIS = "data_analysis"
    GENERAL_CHAT = "general_chat"


class AutomationEngine:
    """
    Routes tasks to the correct workflow and returns structured results.
    """

    async def run(
        self,
        workflow: WorkflowType,
        context: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        task_id = str(uuid.uuid4())[:8]
        started = time.time()

        logger.info(f"[Engine] task={task_id} workflow={workflow} starting")

        try:
            handler = self._get_handler(workflow)
            result = await handler(context, session_id)
            elapsed = round(time.time() - started, 3)

            return {
                "task_id": task_id,
                "workflow": workflow,
                "status": "success",
                "elapsed_seconds": elapsed,
                "timestamp": datetime.utcnow().isoformat(),
                "result": result,
            }

        except Exception as exc:
            logger.exception(f"[Engine] task={task_id} failed: {exc}")
            return {
                "task_id": task_id,
                "workflow": workflow,
                "status": "error",
                "error": str(exc),
                "timestamp": datetime.utcnow().isoformat(),
            }

    # ── Workflow Registry ─────────────────────────────────────────────────────

    def _get_handler(self, workflow: WorkflowType):
        return {
            WorkflowType.EMAIL_PROCESSING: self._email_processing,
            WorkflowType.REPORT_GENERATION: self._report_generation,
            WorkflowType.DATA_ANALYSIS: self._data_analysis,
            WorkflowType.GENERAL_CHAT: self._general_chat,
            WorkflowType.LEAD_EXTRACTION: self._lead_summary,
        }[workflow]

    # ── Workflow Implementations ──────────────────────────────────────────────

    async def _email_processing(
        self, context: Dict[str, Any], session_id: Optional[str]
    ) -> Dict[str, Any]:
        """
        Process raw email text → structured extraction.

        Expected context keys:
          email_content (str) – raw email body / headers
        """
        email_content = context.get("email_content", "")
        if not email_content:
            raise ValueError("email_content is required for email_processing workflow")

        raw = await agent.process_with_prompt(
            EMAIL_PROCESSING_PROMPT,
            {"email_content": email_content},
            structured=True,
        )

        # Fallback if LLM returned plain text instead of JSON
        if isinstance(raw, str):
            raw = {"raw_analysis": raw}

        logger.info("[Engine] Email processed successfully")
        return raw

    async def _report_generation(
        self, context: Dict[str, Any], session_id: Optional[str]
    ) -> Dict[str, Any]:
        """
        Generate a Markdown report from a dataset summary.

        Expected context keys:
          data_summary (str|dict) – description or stats of the dataset
          title        (str)      – optional report title
        """
        data_summary = context.get("data_summary", "")
        if isinstance(data_summary, dict):
            data_summary = json.dumps(data_summary, indent=2)

        report_md = await agent.process_with_prompt(
            REPORT_GENERATION_PROMPT,
            {"data_summary": data_summary},
            structured=False,
        )

        # Persist report to disk
        title = context.get("title", "report")
        safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in title)
        filename = f"{safe_title}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md"
        report_path = settings.reports_output_dir / filename

        report_path.write_text(report_md, encoding="utf-8")
        logger.info(f"[Engine] Report saved → {report_path}")

        return {
            "report_markdown": report_md,
            "saved_to": str(report_path),
            "word_count": len(report_md.split()),
        }

    async def _data_analysis(
        self, context: Dict[str, Any], session_id: Optional[str]
    ) -> Dict[str, Any]:
        """
        Analyse a CSV / dict dataset and return stats + AI insights.

        Expected context keys:
          data     (list[dict] | str CSV path) – dataset
          question (str)                        – user's analysis question
        """
        raw_data = context.get("data", [])
        question = context.get("question", "Summarise this dataset.")

        # Build DataFrame
        if isinstance(raw_data, list) and raw_data:
            df = pd.DataFrame(raw_data)
        elif isinstance(raw_data, str):
            df = pd.read_csv(raw_data)
        else:
            return {"error": "No data provided for analysis"}

        stats = {
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_summary": df.describe(include="number").to_dict()
            if not df.select_dtypes("number").empty
            else {},
            "missing_values": df.isnull().sum().to_dict(),
        }

        # AI interpretation
        summary_text = f"Question: {question}\n\nDataset stats:\n{json.dumps(stats, indent=2)}"
        ai_insights = await agent.process_with_prompt(
            SUMMARISE_PROMPT,
            {"content": summary_text},
            structured=False,
        )

        return {
            "statistics": stats,
            "ai_insights": ai_insights,
            "rows_analysed": len(df),
        }

    async def _general_chat(
        self, context: Dict[str, Any], session_id: Optional[str]
    ) -> Dict[str, Any]:
        """Pass-through to the AI agent for open-ended chat."""
        user_input = context.get("user_input", "")
        result = await agent.chat(user_input, session_id=session_id)
        return {"response": result["response"]}

    async def _lead_summary(
        self, context: Dict[str, Any], session_id: Optional[str]
    ) -> Dict[str, Any]:
        """Summarise pre-extracted leads with AI analysis."""
        leads = context.get("leads", [])
        if not leads:
            return {"message": "No leads provided for analysis"}

        summary = f"Total leads: {len(leads)}\n\nSample (first 5):\n"
        summary += json.dumps(leads[:5], indent=2)

        insights = await agent.process_with_prompt(
            SUMMARISE_PROMPT,
            {"content": summary},
            structured=False,
        )
        return {"total": len(leads), "ai_insights": insights}


# Singleton
automation_engine = AutomationEngine()