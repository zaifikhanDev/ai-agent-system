"""
automation/scheduler.py
────────────────────────
Background task scheduler built on APScheduler.
Registers periodic jobs at startup and allows dynamic job management via API.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from loguru import logger


class TaskScheduler:
    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler(timezone="UTC")
        self._job_registry: Dict[str, dict] = {}

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        if not self._scheduler.running:
            self._scheduler.start()
            logger.info("[Scheduler] Started")

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("[Scheduler] Stopped")

    # ── Job management ────────────────────────────────────────────────────────

    def add_interval_job(
        self,
        func: Callable,
        job_id: str,
        seconds: int = 0,
        minutes: int = 0,
        hours: int = 0,
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        trigger = IntervalTrigger(seconds=seconds, minutes=minutes, hours=hours)
        self._scheduler.add_job(
            func,
            trigger=trigger,
            id=job_id,
            kwargs=kwargs or {},
            replace_existing=True,
        )
        self._job_registry[job_id] = {
            "type": "interval",
            "seconds": seconds + minutes * 60 + hours * 3600,
            "added_at": datetime.utcnow().isoformat(),
        }
        logger.info(f"[Scheduler] Registered interval job: {job_id}")
        return job_id

    def add_cron_job(
        self,
        func: Callable,
        job_id: str,
        cron_expr: str,
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """cron_expr: '0 9 * * 1-5'  (Mon-Fri 9 AM UTC)"""
        parts = cron_expr.split()
        trigger = CronTrigger(
            minute=parts[0],
            hour=parts[1],
            day=parts[2],
            month=parts[3],
            day_of_week=parts[4],
            timezone="UTC",
        )
        self._scheduler.add_job(
            func,
            trigger=trigger,
            id=job_id,
            kwargs=kwargs or {},
            replace_existing=True,
        )
        self._job_registry[job_id] = {
            "type": "cron",
            "cron_expr": cron_expr,
            "added_at": datetime.utcnow().isoformat(),
        }
        logger.info(f"[Scheduler] Registered cron job: {job_id} [{cron_expr}]")
        return job_id

    def remove_job(self, job_id: str) -> bool:
        try:
            self._scheduler.remove_job(job_id)
            self._job_registry.pop(job_id, None)
            logger.info(f"[Scheduler] Removed job: {job_id}")
            return True
        except Exception:
            return False

    def list_jobs(self) -> List[dict]:
        jobs = []
        for job in self._scheduler.get_jobs():
            meta = self._job_registry.get(job.id, {})
            jobs.append({
                "id": job.id,
                "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
                **meta,
            })
        return jobs

    # ── Built-in recurring tasks ───────────────────────────────────────────────

    def register_default_jobs(self) -> None:
        """Register system-level recurring jobs."""

        async def prune_sessions():
            from agent.memory import memory_manager
            n = memory_manager.prune_expired()
            if n:
                logger.info(f"[Scheduler] Pruned {n} expired sessions")

        self.add_interval_job(prune_sessions, job_id="prune_sessions", minutes=15)
        logger.info("[Scheduler] Default jobs registered")


# Singleton
scheduler = TaskScheduler()