"""
Orchestrates the call to the LLM, parses the response, and returns
a ``GeneratedTestCase``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Protocol
from dotenv import load_dotenv

try:
    from json_repair import repair_json as _repair_json
    _JSON_REPAIR_AVAILABLE = True
except ImportError:  # pragma: no cover
    _JSON_REPAIR_AVAILABLE = False

load_dotenv()

import httpx

from models.endpoint import EndpointRepresentation
from models.llm import GeneratedTestCase, LLMTestOutput
from services.prompt_preparation import PromptPreparation

logger = logging.getLogger(__name__)


# Protocol for mockable LLM clients
class LLMClient(Protocol):
    """
    Any async callable that accepts a system prompt and a user prompt
    and returns the raw string response from the LLM.
    """

    async def __call__(
        self, system_prompt: str, user_prompt: str
    ) -> str: ...


# Default OpenAI-compatible client
class OpenAIClient:
    """
    Calls an OpenAI-compatible ``/chat/completions`` endpoint.

    When the primary model responds with HTTP 503 (service unavailable /
    high demand) **or HTTP 429 (rate-limit / LLM quota exhausted)**, the
    request is automatically retried once using the fallback model specified
    by ``AI_FALLBACK_MODEL`` (defaults to ``gemini-3.1-flash-lite`` when not
    set).
    """

    _DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"

    def __init__(self) -> None:
        self._api_key: str = os.getenv("AI_API_KEY")
        self._base_url: str = os.getenv(
            "AI_BASE_URL"
        ).rstrip("/")
        self._model: str = os.getenv("AI_MODEL")
        self._fallback_model: str = os.getenv(
            "AI_FALLBACK_MODEL", self._DEFAULT_FALLBACK_MODEL
        )
        self._timeout: float = float(os.getenv("AI_TIMEOUT"))

    async def __call__(
        self, system_prompt: str, user_prompt: str
    ) -> str:
        """Send a chat-completions request and return the assistant content.

        On HTTP 503 or 429 from the primary model, automatically retries once
        with the fallback model (``AI_FALLBACK_MODEL``).
        """
        if not self._api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it or inject a mock LLM client."
            )

        return await self._request(system_prompt, user_prompt, self._model)

    async def _request(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
    ) -> str:
        """Perform a single ``/chat/completions`` call with *model*.

        On HTTP 503 or 429, retries transparently with ``self._fallback_model``
        if *model* is not already the fallback.
        """
        payload: dict[str, Any] = {
            "model": model,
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

            # On 503 (model overloaded / unavailable) or 429 (rate-limit /
            # LLM quota exhausted), fall back to the alternative model —
            # but only if we haven't already done so.
            if (
                response.status_code in {429, 503}
                and model != self._fallback_model
            ):
                logger.warning(
                    "Primary model '%s' returned %s (%s). "
                    "Retrying with fallback model '%s'.",
                    model,
                    response.status_code,
                    "rate-limited / LLM exhausted"
                    if response.status_code == 429
                    else "service unavailable",
                    self._fallback_model,
                )
                return await self._request(
                    system_prompt, user_prompt, self._fallback_model
                )

            response.raise_for_status()

        data = response.json()
        content: str = data["choices"][0]["message"]["content"]
        return content


# Service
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

    # Public API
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
            auth_schemes=endpoint.auth_schemes,
            endpoint_parameters=endpoint.parameters,
        )

    # LLM call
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
            If the LLM call fails after the HTTP layer.  A 503 or 429 from
            the primary model is handled transparently by ``OpenAIClient``
            before this layer ever sees it.
        """
        logger.debug("Calling LLM...")
        try:
            return await self._llm(system_prompt, user_prompt)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.error(
                "LLM API returned %s: %s",
                status,
                exc.response.text[:500],
            )
            if status in {429, 503}:
                label = (
                    "rate-limited / LLM quota exhausted"
                    if status == 429
                    else "model is unavailable or experiencing high demand"
                )
                raise RuntimeError(
                    f"LLM API error ({status}): {label}, "
                    "and the fallback model also failed."
                ) from exc
            raise RuntimeError(
                f"LLM API error ({status})"
            ) from exc
        except httpx.RequestError as exc:
            logger.error("LLM request failed: %s", exc)
            raise RuntimeError(
                f"LLM request failed: {exc}"
            ) from exc

    # Response parsing
    @staticmethod
    def _coerce_payload_fields(data: dict) -> dict:
        """
        Fix a common LLM double-serialization mistake where ``payload`` is
        emitted as a JSON *string* instead of an inline object/array.

        For example, the LLM might return::

            "payload": "{\"key\": \"value\"}"

        instead of the correct::

            "payload": {"key": "value"}

        ``json_repair`` heals the outer JSON but does not un-stringify nested
        fields, so this step must run after repair but before Pydantic
        validation.
        """

        def _try_parse(value: Any) -> Any:
            """Coerce a string ``payload`` to a native type or ``None``.

            The LLM makes two distinct mistakes:

            1. **Double-serialization** – ``payload`` is a JSON-escaped string
               whose content *is* a valid object/array (e.g. ``"{\"k\": 1}"``).
               → parse it back to a dict/list.

            2. **Bare string** – ``payload`` is a plain English phrase like
               ``"invalid-string-body"`` that cannot be represented as a
               Postman JSON body.
               → drop to ``None`` so the negative test still runs without a
               body override, rather than failing schema validation entirely.
            """
            if not isinstance(value, str):
                return value
            stripped = value.strip()
            if stripped.startswith(("{", "[")):
                # First attempt: direct parse (clean double-serialization)
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, (dict, list)):
                        logger.warning(
                            "LLM double-serialized a 'payload' field — "
                            "auto-parsed string back to %s.",
                            type(parsed).__name__,
                        )
                        return parsed
                except json.JSONDecodeError:
                    pass

                # Second attempt: repair then parse (truncated/malformed JSON string)
                if _JSON_REPAIR_AVAILABLE:
                    try:
                        repaired = _repair_json(stripped, return_objects=False)
                        parsed = json.loads(repaired)
                        if isinstance(parsed, (dict, list)):
                            logger.warning(
                                "LLM double-serialized a 'payload' field with "
                                "malformed/truncated JSON — repaired and parsed back to %s.",
                                type(parsed).__name__,
                            )
                            return parsed
                    except (json.JSONDecodeError, Exception):
                        pass

            # Any remaining string cannot be used as a JSON body — drop it.
            logger.warning(
                "LLM set 'payload' to a bare string (%r) — "
                "coercing to None so the test is not skipped entirely.",
                value[:80],
            )
            return None

        # Coerce positive_test.payload
        positive = data.get("positive_test")
        if isinstance(positive, dict) and "payload" in positive:
            positive["payload"] = _try_parse(positive["payload"])

        # Coerce each negative scenario's payload
        negatives = data.get("negative_tests_array", [])
        if isinstance(negatives, list):
            for scenario in negatives:
                if isinstance(scenario, dict) and "payload" in scenario:
                    scenario["payload"] = _try_parse(scenario["payload"])

        return data

    @staticmethod
    def _parse_response(raw_response: str) -> LLMTestOutput:
        """
        Extract a ``LLMTestOutput`` from the raw LLM text.

        Handles common LLM quirks:
        - Strips markdown code fences (```json ... ```).
        - Strips leading/trailing whitespace.
        - Coerces double-serialized ``payload`` string fields back to objects.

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
            # Attempt automatic repair before giving up.
            # json-repair handles the most common LLM mistake: unescaped
            # double-quotes inside JavaScript string fields.
            if _JSON_REPAIR_AVAILABLE:
                try:
                    repaired = _repair_json(text, return_objects=False)
                    data = json.loads(repaired)
                    logger.warning(
                        "LLM returned malformed JSON — recovered via json-repair. "
                        "Original error: %s",
                        exc,
                    )
                except (json.JSONDecodeError, Exception) as repair_exc:
                    raise ValueError(
                        f"LLM response is not valid JSON and could not be repaired: {exc}. "
                        f"Repair error: {repair_exc}. "
                        f"Raw (first 300 chars): {text[:300]}"
                    ) from exc
            else:
                raise ValueError(
                    f"LLM response is not valid JSON: {exc}. "
                    f"Raw (first 300 chars): {text[:300]}"
                ) from exc

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected a JSON object from LLM, got {type(data).__name__}."
            )

        # Fix double-serialized payload fields before Pydantic sees them
        data = TestCaseGeneration._coerce_payload_fields(data)

        # Validate through Pydantic — catches missing keys and wrong types
        try:
            return LLMTestOutput(**data)
        except Exception as exc:
            raise ValueError(
                f"LLM JSON does not conform to LLMTestOutput schema: {exc}"
            ) from exc

