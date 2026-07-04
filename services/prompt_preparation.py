"""
Module 5 — PromptPreparation

Transforms an ``EndpointRepresentation`` into a structured prompt
consisting of a **system message** (role + output format) and a
**user message** (endpoint context) ready for the OpenAI chat-completions
API shape.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from models.endpoint import EndpointRepresentation, ParameterLocation

logger = logging.getLogger(__name__)

# ── JSON-Schema that the LLM must follow ──────────────────────────────────
_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pre_request_script": {
            "type": "string",
            "description": (
                "JavaScript executed BEFORE the request is sent. "
                "Use it for dynamic variable setup, token generation, etc."
            ),
        },
        "post_request_script": {
            "type": "string",
            "description": (
                "JavaScript executed AFTER the response is received. "
                "Must contain pm.test() assertions."
            ),
        },
    },
    "required": ["pre_request_script", "post_request_script"],
    "additionalProperties": False,
}


class PromptPreparation:
    """
    Builds LLM prompts from endpoint metadata.

    Returns a ``(system_prompt, user_prompt)`` tuple from :meth:`prepare_messages`
    for callers that need both, and a single combined string from
    :meth:`prepare` for backward-compatibility with the router.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare(self, endpoint: EndpointRepresentation) -> str:
        """
        Produce the combined prompt string for a single endpoint.

        The system instructions and endpoint context are concatenated
        with a clear separator so the LLM sees a single coherent prompt
        when used with a single-message API.
        """
        system, user = self.prepare_messages(endpoint)
        return f"{system}\n\n---\n\n{user}"

    def prepare_messages(
        self, endpoint: EndpointRepresentation
    ) -> tuple[str, str]:
        """
        Return ``(system_prompt, user_prompt)`` for chat-completions APIs
        that accept separate message roles.
        """
        return (
            self._build_system_prompt(),
            self._format_endpoint_context(endpoint),
        )

    # ------------------------------------------------------------------
    # System prompt
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        """Static system/role instructions for the LLM."""
        schema_str = json.dumps(_OUTPUT_SCHEMA, indent=2)
        return (
            "You are an expert API-testing engineer.\n"
            "Your task is to write Postman test scripts for a given API endpoint.\n\n"
            "## Rules\n"
            "1. Write idiomatic JavaScript that runs inside the Postman Sandbox.\n"
            "2. In the **pre_request_script**, set up any dynamic variables using\n"
            "   `pm.environment.set(...)` or `pm.variables.set(...)`.  If the\n"
            "   endpoint path contains path variables (e.g. `{user_id}`), assume\n"
            "   they are already stored as Postman environment variables by a\n"
            "   previous request's post_request_script.  Do NOT hardcode sample\n"
            "   IDs — the path variables in the URL template will be resolved\n"
            "   automatically from the environment.  If nothing needs to be set\n"
            "   up, return an empty string.\n"
            "3. In the **post_request_script**, write `pm.test(...)` assertions that:\n"
            "   - Verify the HTTP status code.\n"
            "   - Validate the response body schema/structure where applicable.\n"
            "   - Check important header values when relevant.\n"
            "   - Store response values (e.g. IDs) into environment variables\n"
            "     using `pm.environment.set(\"variable_name\", value)` so that\n"
            "     downstream requests can reference them as `{{variable_name}}`\n"
            "     in the URL path.  The variable name MUST match the path\n"
            "     parameter name used by downstream endpoints (e.g. store\n"
            "     `user_id` if a later endpoint uses `/users/{user_id}`).\n"
            "4. Do NOT use `require()`, `eval()`, or any Node.js-specific API.\n"
            "5. Keep scripts concise and well-commented.\n\n"
            "## Output format\n"
            "Return **only** a single JSON object — no markdown fences, no\n"
            "explanation outside the JSON.  The JSON must conform to this schema:\n\n"
            f"```json\n{schema_str}\n```"
        )

    # ------------------------------------------------------------------
    # User prompt (endpoint context)
    # ------------------------------------------------------------------

    def _format_endpoint_context(
        self, endpoint: EndpointRepresentation
    ) -> str:
        """Serialise endpoint metadata into a structured text block."""
        sections: list[str] = [
            f"## Endpoint: {endpoint.method.value.upper()} {endpoint.path}",
        ]

        if endpoint.operation_id:
            sections.append(f"**Operation ID:** {endpoint.operation_id}")
        if endpoint.summary:
            sections.append(f"**Summary:** {endpoint.summary}")
        if endpoint.description:
            sections.append(f"**Description:** {endpoint.description}")
        if endpoint.tags:
            sections.append(f"**Tags:** {', '.join(endpoint.tags)}")

        # ── Parameters ────────────────────────────────────────────────
        if endpoint.parameters:
            sections.append("\n### Parameters")
            sections.append(self._format_parameters(endpoint))

        # ── Request body ──────────────────────────────────────────────
        if endpoint.request_body:
            sections.append("\n### Request Body")
            sections.append(
                f"**Content-Type:** {endpoint.request_body.content_type}"
            )
            sections.append(
                "```json\n"
                + json.dumps(endpoint.request_body.raw, indent=2)
                + "\n```"
            )

        # ── Responses ─────────────────────────────────────────────────
        if endpoint.responses:
            sections.append("\n### Responses")
            for status_code, schema_obj in endpoint.responses.items():
                sections.append(f"\n**{status_code}** ({schema_obj.content_type})")
                if schema_obj.raw:
                    sections.append(
                        "```json\n"
                        + json.dumps(schema_obj.raw, indent=2, default=str)
                        + "\n```"
                    )

        # ── Security ──────────────────────────────────────────────────
        if endpoint.security:
            sections.append("\n### Security Requirements")
            sections.append(json.dumps(endpoint.security, indent=2))

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_parameters(endpoint: EndpointRepresentation) -> str:
        """Render parameters as a Markdown table."""
        header = "| Name | In | Required | Type | Description | Example |"
        sep = "|---|---|---|---|---|---|"
        rows = [header, sep]
        for p in endpoint.parameters:
            rows.append(
                f"| {p.name} "
                f"| {p.location.value} "
                f"| {'Yes' if p.required else 'No'} "
                f"| {p.schema_type or '-'} "
                f"| {p.description or '-'} "
                f"| {p.example if p.example is not None else '-'} |"
            )
        return "\n".join(rows)
