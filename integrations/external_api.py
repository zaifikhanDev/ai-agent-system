"""
integrations/external_api.py
─────────────────────────────
Generic external API client with:
  • API-key authentication
  • Async HTTP (httpx)
  • Retry with exponential back-off
  • Response caching (in-process, TTL-based)

Currently wired to NewsAPI as a concrete example.
Swap base_url + endpoints to point at any REST API.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import get_settings

settings = get_settings()

# ── Simple in-process cache ────────────────────────────────────────────────────
_cache: Dict[str, tuple[float, Any]] = {}
CACHE_TTL = 300  # 5 minutes


def _cache_get(key: str) -> Optional[Any]:
    if key in _cache:
        ts, val = _cache[key]
        if time.time() - ts < CACHE_TTL:
            return val
        del _cache[key]
    return None


def _cache_set(key: str, value: Any) -> None:
    _cache[key] = (time.time(), value)


# ── API Client ─────────────────────────────────────────────────────────────────

class ExternalAPIClient:
    """
    Reusable async HTTP client.

    Usage:
        async with ExternalAPIClient() as client:
            data = await client.get("/top-headlines", params={"country": "us"})
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = (base_url or settings.external_api_base_url).rstrip("/")
        self.api_key = api_key or settings.external_api_key
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "ExternalAPIClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            headers=self._default_headers(),
        )
        return self

    async def __aexit__(self, *_) -> None:
        if self._client:
            await self._client.aclose()

    def _default_headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # ── HTTP verbs ────────────────────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    async def get(
        self,
        endpoint: str,
        params: Optional[Dict] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        cache_key = f"GET:{endpoint}:{params}"
        if use_cache and (cached := _cache_get(cache_key)):
            logger.debug(f"[API] Cache hit: {cache_key}")
            return cached

        assert self._client, "Use as async context manager"
        extra_params = {"apiKey": self.api_key} if self.api_key else {}
        merged = {**(params or {}), **extra_params}

        logger.info(f"[API] GET {self.base_url}{endpoint} params={list(merged.keys())}")
        response = await self._client.get(endpoint, params=merged)
        response.raise_for_status()
        data = response.json()

        if use_cache:
            _cache_set(cache_key, data)
        return data

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    async def post(
        self,
        endpoint: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        assert self._client, "Use as async context manager"
        logger.info(f"[API] POST {self.base_url}{endpoint}")
        response = await self._client.post(endpoint, json=payload)
        response.raise_for_status()
        return response.json()

    # ── Domain-specific helpers (NewsAPI example) ─────────────────────────────

    async def fetch_top_headlines(
        self,
        query: str = "technology",
        country: str = "us",
        page_size: int = 10,
    ) -> List[Dict[str, Any]]:
        """Fetch headlines from NewsAPI /top-headlines."""
        data = await self.get(
            "/top-headlines",
            params={"q": query, "country": country, "pageSize": page_size},
        )
        articles = data.get("articles", [])
        logger.info(f"[API] Fetched {len(articles)} articles for '{query}'")
        return articles

    async def fetch_everything(
        self,
        query: str,
        from_date: Optional[str] = None,
        sort_by: str = "relevancy",
        page_size: int = 20,
    ) -> List[Dict[str, Any]]:
        """Fetch articles from NewsAPI /everything."""
        params: Dict[str, Any] = {
            "q": query,
            "sortBy": sort_by,
            "pageSize": page_size,
            "language": "en",
        }
        if from_date:
            params["from"] = from_date

        data = await self.get("/everything", params=params)
        return data.get("articles", [])


# ── Convenience factory ────────────────────────────────────────────────────────

def get_api_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> ExternalAPIClient:
    return ExternalAPIClient(base_url=base_url, api_key=api_key)