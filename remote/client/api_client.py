"""Async HTTP client for MemServe OpenAI-compatible API."""
from __future__ import annotations

from typing import Any, Optional

import httpx


class HttpxMemServeClient:
    """Thin wrapper around MemServe /v1/chat/completions and admin endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout_s: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s),
        )

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def chat_completion(
        self,
        prompt: str,
        *,
        session_id: Optional[str] = None,
        max_tokens: int = 64,
        model: str = "default",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [],
            "prompt": prompt,
            "max_tokens": max_tokens,
        }
        if session_id is not None:
            payload["session_id"] = session_id

        resp = await self._client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def metrics(self) -> dict[str, Any]:
        resp = await self._client.get("/metrics")
        resp.raise_for_status()
        return resp.json()

    async def instances(self) -> dict[str, Any]:
        resp = await self._client.get("/instances")
        resp.raise_for_status()
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "HttpxMemServeClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()
