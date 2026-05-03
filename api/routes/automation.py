"""
api/routes/automation.py
─────────────────────────
Automation workflow endpoints:
  POST /api/v1/automation/run           → run a named workflow
  POST /api/v1/automation/email         → process email content
  POST /api/v1/automation/report        → generate a report
  POST /api/v1/automation/analyse       → analyse a dataset
  GET  /api/v1/automation/jobs          → list scheduled jobs
  POST /api/v1/automation/jobs          → add a new scheduled job
  DELETE /api/v1/automation/jobs/{id}   → remove a scheduled job
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from automation.engine import WorkflowType, automation_engine
from automation.scheduler import scheduler

router = APIRouter(prefix="/api/v1/automation", tags=["Automation"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class WorkflowRequest(BaseModel):
    workflow: WorkflowType
    context: Dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None


class EmailRequest(BaseModel):
    email_content: str = Field(..., min_length=10)
    session_id: Optional[str] = None


class ReportRequest(BaseModel):
    data_summary: Any
    title: str = "AI Generated Report"
    session_id: Optional[str] = None


class DataAnalysisRequest(BaseModel):
    data: List[Dict[str, Any]]
    question: str = "Summarise this dataset and identify key trends."
    session_id: Optional[str] = None


class ScheduleJobRequest(BaseModel):
    job_id: str
    job_type: str = "interval"            # "interval" | "cron"
    cron_expr: Optional[str] = None       # for cron type
    interval_minutes: Optional[int] = None  # for interval type
    workflow: WorkflowType = WorkflowType.GENERAL_CHAT
    context: Dict[str, Any] = Field(default_factory=dict)


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/run", summary="Run any automation workflow")
async def run_workflow(req: WorkflowRequest):
    """Generic endpoint — submit any workflow by name with its context."""
    return await automation_engine.run(
        workflow=req.workflow,
        context=req.context,
        session_id=req.session_id,
    )


@router.post("/email", summary="Process and extract structure from email content")
async def process_email(req: EmailRequest):
    """
    Extracts: intent, priority, key entities, action items, and suggested reply
    from raw email text.
    """
    return await automation_engine.run(
        workflow=WorkflowType.EMAIL_PROCESSING,
        context={"email_content": req.email_content},
        session_id=req.session_id,
    )


@router.post("/report", summary="Generate a Markdown report from data")
async def generate_report(req: ReportRequest):
    """
    Generates a structured Markdown report and saves it to the reports directory.
    """
    return await automation_engine.run(
        workflow=WorkflowType.REPORT_GENERATION,
        context={"data_summary": req.data_summary, "title": req.title},
        session_id=req.session_id,
    )


@router.post("/analyse", summary="Analyse a dataset with AI insights")
async def analyse_data(req: DataAnalysisRequest):
    """
    Computes statistical summaries and generates AI-written insights.
    """
    return await automation_engine.run(
        workflow=WorkflowType.DATA_ANALYSIS,
        context={"data": req.data, "question": req.question},
        session_id=req.session_id,
    )


# ── Scheduler routes ──────────────────────────────────────────────────────────

@router.get("/jobs", summary="List all scheduled jobs")
async def list_jobs():
    return {"jobs": scheduler.list_jobs()}


@router.post("/jobs", summary="Schedule a recurring automation job")
async def add_job(req: ScheduleJobRequest):
    async def _job_runner():
        await automation_engine.run(req.workflow, req.context)

    if req.job_type == "cron":
        if not req.cron_expr:
            raise HTTPException(status_code=400, detail="cron_expr required for cron jobs")
        scheduler.add_cron_job(_job_runner, req.job_id, req.cron_expr)
    else:
        minutes = req.interval_minutes or 60
        scheduler.add_interval_job(_job_runner, req.job_id, minutes=minutes)

    return {"status": "scheduled", "job_id": req.job_id}


@router.delete("/jobs/{job_id}", summary="Remove a scheduled job")
async def remove_job(job_id: str):
    removed = scheduler.remove_job(job_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": "removed", "job_id": job_id}