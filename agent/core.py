"""
agent/core.py
─────────────
The central AI agent.  Handles:
  • LLM communication (OpenAI)
  • Conversation memory injection
  • Workflow routing via intent detection
  • Retry logic with exponential back-off
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Optional

from loguru import logger
from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agent.memory import memory_manager
from agent.prompts import (
    AGENT_SYSTEM_PROMPT,
    WORKFLOW_DECISION_PROMPT,
)
from config.settings import get_settings

settings = get_settings()


class AIAgent:
    """
    Intelligent agent that wraps an LLM and adds:
    - per-session conversation memory
    - automatic workflow routing
    - structured / unstructured response handling
    """

    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=settings.openai_api_key or "DEMO_MODE")
        self.model = settings.openai_model
        self.demo_mode = not settings.openai_api_key  # graceful fallback

    # ── Public interface ──────────────────────────────────────────────────────

    async def chat(
        self,
        user_input: str,
        session_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Main entry point.  Returns a dict with:
          response   – assistant text
          session_id – current session
          workflow   – detected workflow (if routed)
          tokens     – usage info
        """
        session_id = session_id or str(uuid.uuid4())

        # 1. Detect intent / choose workflow
        workflow_info = await self._detect_workflow(user_input)

        # 2. Store user message
        memory_manager.add_user_message(session_id, user_input)

        # 3. Build message list for LLM
        history = memory_manager.get_history(session_id)
        messages = self._build_messages(history, system_prompt)

        # 4. Call LLM
        response_text, usage = await self._call_llm(messages)

        # 5. Store assistant reply
        memory_manager.add_assistant_message(session_id, response_text)

        logger.info(
            f"[Agent] session={session_id} workflow={workflow_info.get('workflow')} "
            f"tokens={usage.get('total_tokens', '?')}"
        )

        return {
            "response": response_text,
            "session_id": session_id,
            "workflow": workflow_info,
            "tokens": usage,
        }

    async def process_with_prompt(
        self,
        prompt_template: str,
        context: Dict[str, Any],
        structured: bool = False,
    ) -> Any:
        """
        One-shot processing with a filled prompt template.
        If structured=True, attempts JSON parsing of the response.
        """
        filled_prompt = prompt_template.format(**context)

        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": filled_prompt},
        ]

        response_text, _ = await self._call_llm(messages)

        if structured:
            return self._safe_parse_json(response_text)
        return response_text

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_messages(
        self,
        history: list,
        system_prompt: Optional[str],
    ) -> list:
        sys_content = system_prompt or AGENT_SYSTEM_PROMPT
        system_msg = {"role": "system", "content": sys_content}

        # If first message in history is a system message, skip it
        if history and history[0]["role"] == "system":
            return [system_msg] + history[1:]
        return [system_msg] + history

    async def _call_llm(self, messages: list) -> tuple[str, dict]:
        if self.demo_mode:
            return self._demo_response(messages), {}

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        ):
            with attempt:
                resp = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=settings.openai_max_tokens,
                    temperature=settings.openai_temperature,
                )
                text = resp.choices[0].message.content or ""
                usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                }
                return text, usage

    async def _detect_workflow(self, user_input: str) -> dict:
        """Use LLM to decide which automation workflow fits the input."""
        prompt = WORKFLOW_DECISION_PROMPT.format(user_input=user_input)
        messages = [
            {"role": "system", "content": "You are a workflow routing engine."},
            {"role": "user", "content": prompt},
        ]
        try:
            response_text, _ = await self._call_llm(messages)
            return self._safe_parse_json(response_text) or {"workflow": "general_chat"}
        except Exception:
            return {"workflow": "general_chat", "confidence": 0.5}

    @staticmethod
    def _safe_parse_json(text: str) -> Optional[dict]:
        """Strip markdown fences and parse JSON safely."""
        cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            return None

    @staticmethod
    def _demo_response(messages: list) -> str:
        """Fallback response when no API key is configured."""
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        return (
            f"[DEMO MODE — configure OPENAI_API_KEY in .env]\n\n"
            f"I received your message: '{last_user[:80]}...'\n\n"
            "In production, this would return a real AI-generated response."
        )


# Singleton
agent = AIAgent()