"""
Module 6 — TestCaseGeneration

Orchestrates the call to the LLM, parses the response, and returns
a ``GeneratedTestCase``.

The LLM client is **mockable by design**: inject any callable that
matches the ``LLMClient`` protocol, or leave the default which calls
the OpenAI-compatible chat-completions endpoint.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Protocol

import httpx

from models.endpoint import EndpointRepresentation
from models.llm import GeneratedTestCase, LLMTestOutput
from services.prompt_preparation import PromptPreparation

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol for mockable LLM clients
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    """
    Any async callable that accepts a system prompt and a user prompt
    and returns the raw string response from the LLM.
    """

    async def __call__(
        self, system_prompt: str, user_prompt: str
    ) -> str: ...


# ---------------------------------------------------------------------------
# Default OpenAI-compatible client
# ---------------------------------------------------------------------------

class OpenAIClient:
    """
    Calls an OpenAI-compatible ``/chat/completions`` endpoint.

    Configuration is read from environment variables:

    - ``OPENAI_API_KEY``   — required.
    - ``OPENAI_BASE_URL``  — defaults to ``https://api.openai.com/v1``.
    - ``OPENAI_MODEL``     — defaults to ``gpt-4o-mini``.
    - ``OPENAI_TIMEOUT``   — request timeout in seconds (default 60).
    """

    def __init__(self) -> None:
        self._api_key: str = os.getenv("OPENAI_API_KEY", "")
        self._base_url: str = os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
        self._model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._timeout: float = float(os.getenv("OPENAI_TIMEOUT", "60"))

    async def __call__(
        self, system_prompt: str, user_prompt: str
    ) -> str:
        """Send a chat-completions request and return the assistant content."""
        if not self._api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it or inject a mock LLM client."
            )

        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()

        data = response.json()
        content: str = data["choices"][0]["message"]["content"]
        return content


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class TestCaseGeneration:
    """
    Sends a prepared prompt to the configured LLM and parses the response
    into a ``GeneratedTestCase``.

    Parameters
    ----------
    llm_client : LLMClient | None
        An async callable matching the ``LLMClient`` protocol.
        Pass ``None`` (the default) to use :class:`OpenAIClient`.
    prompt_service : PromptPreparation | None
        Override the prompt builder (useful for testing).
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        prompt_service: PromptPreparation | None = None,
    ) -> None:
        self._llm = llm_client or OpenAIClient()
        self._prompt = prompt_service or PromptPreparation()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(
        self, endpoint: EndpointRepresentation, prompt: str
    ) -> GeneratedTestCase:
        """
        Send *prompt* to the LLM and return the generated test case.

        Parameters
        ----------
        endpoint : EndpointRepresentation
            The endpoint being tested (metadata carried into the result).
        prompt : str
            The fully-prepared prompt string (kept for backward compat
            with the router — we split it back into system/user internally).

        Returns
        -------
        GeneratedTestCase
        """
        # Use the prompt service to get properly separated messages
        system_prompt, user_prompt = self._prompt.prepare_messages(endpoint)

        raw_response = await self._call_llm(system_prompt, user_prompt)
        test_output = self._parse_response(raw_response)

        return GeneratedTestCase(
            endpoint_path=endpoint.path,
            endpoint_method=endpoint.method.value,
            test_output=test_output,
        )

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    async def _call_llm(
        self, system_prompt: str, user_prompt: str
    ) -> str:
        """
        Delegate to the injected LLM client.

        Returns
        -------
        str
            Raw text response from the LLM.

        Raises
        ------
        RuntimeError
            If the LLM call fails after the HTTP layer.
        """
        logger.debug("Calling LLM...")
        try:
            return await self._llm(system_prompt, user_prompt)
        except httpx.HTTPStatusError as exc:
            logger.error(
                "LLM API returned %s: %s",
                exc.response.status_code,
                exc.response.text[:500],
            )
            raise RuntimeError(
                f"LLM API error ({exc.response.status_code})"
            ) from exc
        except httpx.RequestError as exc:
            logger.error("LLM request failed: %s", exc)
            raise RuntimeError(
                f"LLM request failed: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(raw_response: str) -> LLMTestOutput:
        """
        Extract a ``LLMTestOutput`` from the raw LLM text.

        Handles common LLM quirks:
        - Strips markdown code fences (```json ... ```).
        - Strips leading/trailing whitespace.

        Raises
        ------
        ValueError
            If the response cannot be parsed into the expected schema.
        """
        text = raw_response.strip()

        # Strip markdown code fences if the LLM wrapped its output
        fence_pattern = re.compile(
            r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", re.DOTALL
        )
        match = fence_pattern.match(text)
        if match:
            text = match.group(1).strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LLM response is not valid JSON: {exc}. "
                f"Raw (first 300 chars): {text[:300]}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected a JSON object from LLM, got {type(data).__name__}."
            )

        # Validate through Pydantic
        try:
            return LLMTestOutput(**data)
        except Exception as exc:
            raise ValueError(
                f"LLM JSON does not conform to LLMTestOutput schema: {exc}"
            ) from exc
