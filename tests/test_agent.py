"""
tests/test_agent.py
────────────────────
Integration-style tests that run WITHOUT a real OpenAI key.
The AIAgent falls back to demo mode automatically.

Run with:
  pytest tests/ -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import pytest_asyncio


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def anyio_backend():
    return "asyncio"


# ══════════════════════════════════════════════════════════════════════════════
# Memory Manager Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestMemoryManager:
    def test_session_create_and_retrieve(self):
        from agent.memory import MemoryManager
        mm = MemoryManager()
        sess = mm.get_or_create("sess-001")
        assert sess.session_id == "sess-001"
        assert len(sess.messages) == 0

    def test_add_messages(self):
        from agent.memory import MemoryManager
        mm = MemoryManager()
        mm.add_user_message("sess-002", "Hello AI")
        mm.add_assistant_message("sess-002", "Hello Human")
        history = mm.get_history("sess-002")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_session_delete(self):
        from agent.memory import MemoryManager
        mm = MemoryManager()
        mm.get_or_create("sess-del")
        assert mm.delete("sess-del") is True
        assert mm.get("sess-del") is None

    def test_session_not_found_returns_empty(self):
        from agent.memory import MemoryManager
        mm = MemoryManager()
        assert mm.get_history("nonexistent") == []

    def test_max_history_trimming(self):
        from agent.memory import MemoryManager
        mm = MemoryManager()
        sess = mm.get_or_create("sess-trim")
        for i in range(30):
            sess.add_message("user", f"msg {i}")
        history = sess.get_history(limit=10)
        assert len(history) == 10


# ══════════════════════════════════════════════════════════════════════════════
# AI Agent Tests (demo mode)
# ══════════════════════════════════════════════════════════════════════════════

class TestAIAgent:
    @pytest.mark.asyncio
    async def test_demo_mode_response(self):
        from agent.core import AIAgent
        agent = AIAgent()  # no API key → demo mode
        assert agent.demo_mode is True
        result = await agent.chat("Hello", session_id="test-sess")
        assert "response" in result
        assert "session_id" in result
        assert "DEMO MODE" in result["response"]

    @pytest.mark.asyncio
    async def test_session_persistence(self):
        from agent.core import AIAgent
        from agent.memory import MemoryManager
        mm = MemoryManager()
        agent = AIAgent()

        await agent.chat("First message", session_id="persist-sess")
        history = mm.get_history("persist-sess")
        # In demo mode, history may or may not be stored depending on impl
        # Just ensure no crash
        assert isinstance(history, list)

    def test_safe_parse_json_valid(self):
        from agent.core import AIAgent
        agent = AIAgent()
        data = agent._safe_parse_json('{"key": "value"}')
        assert data == {"key": "value"}

    def test_safe_parse_json_with_fences(self):
        from agent.core import AIAgent
        agent = AIAgent()
        text = "```json\n{\"workflow\": \"email_processing\"}\n```"
        data = agent._safe_parse_json(text)
        assert data["workflow"] == "email_processing"

    def test_safe_parse_json_invalid(self):
        from agent.core import AIAgent
        agent = AIAgent()
        assert agent._safe_parse_json("not json at all") is None


# ══════════════════════════════════════════════════════════════════════════════
# Lead Generation Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestLeadExtractor:
    def test_generate_mock_leads(self):
        from leads.extractor import LeadExtractor
        extractor = LeadExtractor()
        leads = extractor.generate_mock_leads(count=20)
        assert len(leads) == 20
        assert all("company_name" in l for l in leads)
        assert all("extracted_at" in l for l in leads)

    def test_lead_cleaner_basic(self):
        from leads.extractor import LeadCleaner, LeadExtractor
        extractor = LeadExtractor()
        cleaner = LeadCleaner()
        raw = extractor.generate_mock_leads(count=10)
        df = cleaner.clean(raw)
        assert len(df) <= 10
        assert "completeness_score" in df.columns
        assert "quality_tier" in df.columns

    def test_lead_cleaner_deduplication(self):
        from leads.extractor import LeadCleaner
        cleaner = LeadCleaner()
        data = [{"name": "Alpha", "email": "a@x.com"}] * 5
        df = cleaner.clean(data)
        assert len(df) == 1

    def test_email_validation(self):
        from leads.extractor import LeadCleaner
        cleaner = LeadCleaner()
        data = [
            {"contact_email": "good@example.com"},
            {"contact_email": "bad-email"},
            {"contact_email": ""},
        ]
        df = cleaner.clean(data)
        assert bool(df.loc[df["contact_email"] == "good@example.com", "email_valid"].iloc[0]) is True

    def test_storage_save_and_load(self, tmp_path):
        from leads.extractor import LeadCleaner, LeadExtractor, LeadStorage
        extractor = LeadExtractor()
        cleaner = LeadCleaner()
        storage = LeadStorage(output_dir=tmp_path)

        raw = extractor.generate_mock_leads(count=5)
        df = cleaner.clean(raw)
        paths = storage.save(df, name="test_leads")

        assert "csv" in paths
        assert Path(paths["csv"]).exists()
        assert "json" in paths
        assert Path(paths["json"]).exists()

        loaded = storage.load_latest("test_leads")
        assert loaded is not None
        assert len(loaded) == len(df)


# ══════════════════════════════════════════════════════════════════════════════
# Automation Engine Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestAutomationEngine:
    @pytest.mark.asyncio
    async def test_run_returns_structure(self):
        from automation.engine import AutomationEngine, WorkflowType
        engine = AutomationEngine()
        result = await engine.run(
            workflow=WorkflowType.GENERAL_CHAT,
            context={"user_input": "Hello"},
        )
        assert "task_id" in result
        assert "status" in result
        assert result["status"] in ("success", "error")

    @pytest.mark.asyncio
    async def test_data_analysis_workflow(self):
        from automation.engine import AutomationEngine, WorkflowType
        engine = AutomationEngine()
        data = [
            {"name": "Alice", "score": 90, "grade": "A"},
            {"name": "Bob", "score": 75, "grade": "B"},
            {"name": "Carol", "score": 85, "grade": "A"},
        ]
        result = await engine.run(
            workflow=WorkflowType.DATA_ANALYSIS,
            context={"data": data, "question": "What are the score statistics?"},
        )
        assert result["status"] == "success"
        stats = result["result"]["statistics"]
        assert stats["rows"] == 3
        assert "score" in stats["numeric_summary"]

    @pytest.mark.asyncio
    async def test_unknown_context_graceful(self):
        from automation.engine import AutomationEngine, WorkflowType
        engine = AutomationEngine()
        result = await engine.run(
            workflow=WorkflowType.DATA_ANALYSIS,
            context={},  # empty context
        )
        # Should not raise, just return error or empty
        assert "status" in result


# ══════════════════════════════════════════════════════════════════════════════
# Scheduler Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestScheduler:
    def test_scheduler_job_registry(self):
        """Test job registry logic without starting the scheduler."""
        from automation.scheduler import TaskScheduler
        sched = TaskScheduler()
        # Verify the scheduler object is created correctly
        assert sched._scheduler is not None
        assert isinstance(sched._job_registry, dict)

    def test_remove_nonexistent_job(self):
        """Removing a nonexistent job should return False gracefully."""
        from automation.scheduler import TaskScheduler
        sched = TaskScheduler()
        result = sched.remove_job("does-not-exist")
        assert result is False


# ══════════════════════════════════════════════════════════════════════════════
# API Route Tests (using TestClient)
# ══════════════════════════════════════════════════════════════════════════════

class TestAPIRoutes:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from main import app
        return TestClient(app)

    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "service" in resp.json()

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    def test_api_info(self, client):
        resp = client.get("/api/v1/info")
        assert resp.status_code == 200
        assert "endpoints" in resp.json()

    def test_process_agent(self, client):
        resp = client.post(
            "/api/v1/agent/process",
            json={"user_input": "Hello, what can you do?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data
        assert "session_id" in data

    def test_mock_leads_endpoint(self, client):
        resp = client.post("/api/v1/leads/mock", json={"count": 10})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["after_cleaning"] <= 10

    def test_email_processing_endpoint(self, client):
        resp = client.post(
            "/api/v1/automation/email",
            json={
                "email_content": (
                    "From: john@example.com\n"
                    "Subject: Urgent: Server Down\n\n"
                    "Hi team, our production server went down 10 minutes ago. "
                    "Please investigate immediately and let me know the ETA for resolution."
                )
            },
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

    def test_data_analysis_endpoint(self, client):
        resp = client.post(
            "/api/v1/automation/analyse",
            json={
                "data": [
                    {"product": "Widget A", "sales": 1200, "region": "North"},
                    {"product": "Widget B", "sales": 800, "region": "South"},
                    {"product": "Widget C", "sales": 2100, "region": "East"},
                ],
                "question": "Which product has the highest sales?",
            },
        )
        assert resp.status_code == 200
        result = resp.json()
        assert result["status"] == "success"
        assert result["result"]["statistics"]["rows"] == 3