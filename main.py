main.py
────────
FastAPI application entry point.

Startup sequence:
  1. Validate settings
  2. Start background scheduler
  3. Register all API routers

Run locally:
  uvicorn main:app --reload --port 8000

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from api.routes.agent import router as agent_router
from api.routes.automation import router as automation_router
from api.routes.leads import router as leads_router
from automation.scheduler import scheduler
from config.settings import get_settings

settings = get_settings()


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────────
    logger.info(f"╔══════════════════════════════════════════╗")
    logger.info(f"║  {settings.app_name:<40}║")
    logger.info(f"║  Version : {settings.app_version:<31}║")
    logger.info(f"║  Env     : {settings.app_env:<31}║")
    logger.info(f"║  Model   : {settings.openai_model:<31}║")
    logger.info(f"╚══════════════════════════════════════════╝")

    settings.ensure_dirs()
    scheduler.start()
    scheduler.register_default_jobs()

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    scheduler.shutdown()
    logger.info("[App] Shutdown complete")


# ── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Intelligent AI Automation Agent — FastAPI backend with LLM integration, "
        "workflow automation, lead generation, and task scheduling."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else ["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global error handler ──────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )

# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(agent_router)
app.include_router(automation_router)
app.include_router(leads_router)

# ── Health / Info endpoints ───────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    from agent.memory import memory_manager
    return {
        "status": "healthy",
        "active_sessions": len(memory_manager.active_sessions()),
        "scheduled_jobs": len(scheduler.list_jobs()),
        "env": settings.app_env,
    }


@app.get("/api/v1/info", tags=["Health"])
async def api_info():
    return {
        "endpoints": {
            "agent": {
                "POST /api/v1/agent/input": "Store user message",
                "POST /api/v1/agent/process": "Process with AI agent",
                "GET  /api/v1/agent/output": "Retrieve session history",
            },
            "automation": {
                "POST /api/v1/automation/email": "Process email",
                "POST /api/v1/automation/report": "Generate report",
                "POST /api/v1/automation/analyse": "Analyse dataset",
            },
            "leads": {
                "POST /api/v1/leads/github": "Extract GitHub leads",
                "POST /api/v1/leads/mock": "Generate mock leads",
                "GET  /api/v1/leads/latest": "Load saved leads",
            },
        }
    }


# ── CLI runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_level="info",
    )