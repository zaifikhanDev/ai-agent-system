"""
api/routes/leads.py
────────────────────
Lead generation endpoints:
  POST /api/v1/leads/github   → extract leads from GitHub API
  POST /api/v1/leads/scrape   → scrape a given URL
  POST /api/v1/leads/mock     → generate mock leads (demo/testing)
  GET  /api/v1/leads/latest   → load the most recently saved leads
  POST /api/v1/leads/analyse  → AI analysis of provided leads
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, HttpUrl

from automation.engine import WorkflowType, automation_engine
from leads.extractor import LeadCleaner, LeadStorage, lead_pipeline

router = APIRouter(prefix="/api/v1/leads", tags=["Lead Generation"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class GitHubLeadsRequest(BaseModel):
    query: str = "artificial intelligence"
    min_stars: int = Field(default=50, ge=0)
    limit: int = Field(default=30, ge=1, le=100)


class ScrapeRequest(BaseModel):
    url: str
    css_selector: str = "article"


class MockLeadsRequest(BaseModel):
    count: int = Field(default=50, ge=1, le=500)


class LeadsAnalysisRequest(BaseModel):
    leads: List[dict]
    session_id: Optional[str] = None


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/github", summary="Extract leads from GitHub public API")
async def github_leads(req: GitHubLeadsRequest):
    """
    Queries GitHub repositories matching the search term,
    cleans the data, and saves to CSV + JSON.
    """
    summary = await lead_pipeline.run_github(
        query=req.query, limit=req.limit
    )
    return {"status": "success", **summary}


@router.post("/scrape", summary="Scrape leads from a URL")
async def scrape_leads(req: ScrapeRequest):
    """
    Scrapes a webpage and extracts items matching the CSS selector.
    Be mindful of robots.txt and site terms of service.
    """
    from leads.extractor import LeadExtractor
    extractor = LeadExtractor()
    raw = await extractor.scrape_page(req.url, target_selector=req.css_selector)

    if not raw:
        raise HTTPException(status_code=404, detail="No items found with that selector")

    cleaner = LeadCleaner()
    storage = LeadStorage()
    df = cleaner.clean(raw)
    paths = storage.save(df, name="scraped_leads")

    return {
        "status": "success",
        "total_scraped": len(raw),
        "after_cleaning": len(df),
        "saved_files": paths,
        "sample": df.head(3).where(df.notna(), None).to_dict("records"),
    }


@router.post("/mock", summary="Generate mock leads for demo/testing")
async def mock_leads(req: MockLeadsRequest):
    """
    Generates synthetic lead data for demos or integration testing.
    No external calls are made.
    """
    import math
    from fastapi.responses import JSONResponse as _JSONResponse

    def _nan_safe(obj):
        if isinstance(obj, float) and math.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: _nan_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_nan_safe(i) for i in obj]
        return obj

    summary = await lead_pipeline.run_mock(count=req.count)
    return _JSONResponse(content=_nan_safe({"status": "success", **summary}))


@router.get("/latest", summary="Load the most recently saved lead dataset")
async def get_latest_leads(limit: int = Query(default=20, le=500)):
    """Returns the last saved leads CSV as JSON records."""
    storage = LeadStorage()
    df = storage.load_latest()
    if df is None:
        raise HTTPException(status_code=404, detail="No leads saved yet. Run /mock or /github first.")

    records = df.head(limit).where(df.notna(), None).to_dict("records")
    return {
        "total_in_file": len(df),
        "returned": len(records),
        "leads": records,
    }


@router.post("/analyse", summary="AI analysis of a lead dataset")
async def analyse_leads(req: LeadsAnalysisRequest):
    """
    Sends the provided leads to the AI for quality scoring and insights.
    """
    return await automation_engine.run(
        workflow=WorkflowType.LEAD_EXTRACTION,
        context={"leads": req.leads},
        session_id=req.session_id,
    )