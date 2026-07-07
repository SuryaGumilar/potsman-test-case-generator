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
from services.endpoint_sorter import EndpointSorter

logger = logging.getLogger(__name__)

_sorter = EndpointSorter()

# ── JSON-Schema that the LLM must follow ──────────────────────────────────
_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["positive_test", "negative_tests_array"],
    "additionalProperties": False,
    "properties": {
        "positive_test": {
            "type": "object",
            "required": ["payload", "pre_request_script", "post_request_script"],
            "additionalProperties": False,
            "description": "The happy-path (valid-input) test case.",
            "properties": {
                "payload": {
                    "type": "object",
                    "description": (
                        "A concrete, valid JSON request body. "
                        "Empty object {} for endpoints with no body (GET, DELETE, etc.)."
                    ),
                },
                "pre_request_script": {
                    "type": "string",
                    "description": (
                        "JavaScript executed BEFORE the request is sent. "
                        "Use for dynamic variable setup, token generation, etc. "
                        "Return empty string if nothing is needed."
                    ),
                },
                "post_request_script": {
                    "type": "string",
                    "description": (
                        "JavaScript executed AFTER the response is received. "
                        "Must contain pm.test() assertions for the SUCCESS scenario "
                        "(correct status code, response shape, stored env variables)."
                    ),
                },
            },
        },
        "negative_tests_array": {
            "type": "array",
            "description": (
                "An array of negative-test scenario objects. "
                "Each object describes ONE bad-input case and its expected HTTP status."
            ),
            "items": {
                "type": "object",
                "required": ["description", "technique", "payload", "expected_status"],
                "additionalProperties": False,
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "One sentence describing what makes this input invalid.",
                    },
                    "technique": {
                        "type": "string",
                        "enum": ["EP", "BVA"],
                        "description": (
                            "Testing technique used: "
                            "'EP' = Equivalence Partitioning (invalid class), "
                            "'BVA' = Boundary Value Analysis (just outside valid range)."
                        ),
                    },
                    "payload": {
                        "description": (
                            "The bad-input request body dict, or null for "
                            "endpoints with no body."
                        ),
                    },
                    "expected_status": {
                        "type": "integer",
                        "description": "The HTTP status code the API should return for this bad input (e.g. 400, 401, 422).",
                    },
                },
            },
        },
    },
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

        If the endpoint is detected as an auth/login endpoint the prompt
        will include additional instructions to save the auth token.
        """
        system, user = self.prepare_messages(endpoint)
        return f"{system}\n\n---\n\n{user}"

    def prepare_messages(
        self, endpoint: EndpointRepresentation
    ) -> tuple[str, str]:
        """
        Return ``(system_prompt, user_prompt)`` for chat-completions APIs
        that accept separate message roles.

        Auth/login endpoints automatically receive additional instructions
        to save the returned token into Postman environment variables.
        """
        user_prompt = self._format_endpoint_context(endpoint)

        if _sorter.is_auth_endpoint(endpoint):
            user_prompt += self._auth_token_instructions()
            logger.info(
                "Injected auth-token-saving instructions for %s %s.",
                endpoint.method.value.upper(),
                endpoint.path,
            )

        return (
            self._build_system_prompt(),
            user_prompt,
        )

    # ------------------------------------------------------------------
    # Auth-specific prompt addendum
    # ------------------------------------------------------------------

    @staticmethod
    def _auth_token_instructions() -> str:
        """
        Return additional prompt text instructing the LLM to extract the
        auth token from the response and persist it via
        ``pm.environment.set`` so that downstream requests can reference
        ``{{bearer_token}}`` automatically.
        """
        return (
            "\n\n### ⚠️ Authentication Token Handling (MANDATORY)\n"
            "This endpoint is an **authentication / login** endpoint.\n"
            "In the **post_request_script** you MUST:\n\n"
            "1. Parse the JSON response body.\n"
            "2. Extract the access / bearer token from the response \n"
            "   (commonly found at `access_token`, `token`, \n"
            "    `data.access_token`, `data.token`, or similar).\n"
            "3. Save it into the Postman environment so all subsequent\n"
            "   requests can use it:\n\n"
            "```js\n"
            "const jsonData = pm.response.json();\n"
            "// Adapt the property path to match the actual response schema above.\n"
            "const token = jsonData.access_token || jsonData.token || "
            "(jsonData.data && (jsonData.data.access_token || jsonData.data.token));\n"
            "if (token) {\n"
            '    pm.environment.set("bearer_token", token);\n'
            "}\n"
            "// If the response also contains a token_type or refresh_token,\n"
            "// save them as well:\n"
            "// pm.environment.set(\"token_type\", jsonData.token_type || \"Bearer\");\n"
            "// pm.environment.set(\"refresh_token\", jsonData.refresh_token);\n"
            "```\n\n"
            "4. Combine this with the usual `pm.test()` status-code and\n"
            "   schema assertions — do NOT omit the assertions.\n"
        )

    # ------------------------------------------------------------------
    # System prompt
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        """Static system/role instructions for the LLM."""
        schema_str = json.dumps(_OUTPUT_SCHEMA, indent=2)
        return (
            "You are an expert API-testing engineer specialising in black-box "
            "test-case design.\n"
            "Your task is to produce a structured test plan for a given API "
            "endpoint, covering both the happy path and a comprehensive set of "
            "negative inputs.\n\n"

            "## Output structure\n"
            "Return exactly ONE JSON object with two top-level keys:\n\n"

            "### 1. positive_test\n"
            "The happy-path (all-valid-inputs) test case.  It must contain:\n"
            "- `payload` — a concrete, valid JSON request body. Use `{}` for "
            "  endpoints with no body (GET, DELETE, etc.).\n"
            "- `pre_request_script` — JavaScript run BEFORE the request is sent.\n"
            "  * Set up dynamic variables with `pm.environment.set(...)`.\n"
            "  * Path variables (e.g. `{{user_id}}`) are already stored in the\n"
            "    environment by a previous request — do NOT hardcode IDs.\n"
            "  * Return empty string `\"\"` if nothing needs setting up.\n"
            "- `post_request_script` — JavaScript run AFTER the response.\n"
            "  * Must include `pm.test()` assertions for:\n"
            "    – The expected success status code.\n"
            "    – Response body shape / key fields.\n"
            "    – Important headers (e.g. Content-Type) when relevant.\n"
            "  * Use `pm.environment.set(\"variable_name\", value)` to persist\n"
            "    IDs or tokens so downstream requests can use them as\n"
            "    `{{variable_name}}` in their URL.  The variable name MUST match\n"
            "    the path parameter used by dependent endpoints.\n"
            "  * Do NOT use `require()`, `eval()`, or any Node.js API.\n\n"

            "### 2. negative_tests_array\n"
            "An array of negative-input scenarios.  Aim for 3–6 entries that "
            "collectively apply both:\n"
            "- **Equivalence Partitioning (EP)**: pick one representative value "
            "  from each invalid equivalence class (e.g. wrong type, missing "
            "  required field, forbidden value).\n"
            "- **Boundary Value Analysis (BVA)**: pick values just outside valid "
            "  boundaries (e.g. string one character too long, integer one below "
            "  minimum, empty string where non-empty is required).\n\n"
            "Each entry MUST have:\n"
            "- `description` — one sentence explaining what makes this input invalid.\n"
            "- `technique` — `\"EP\"` or `\"BVA\"`.\n"
            "- `payload` — the bad-input request body dict, or `null` for no-body "
            "  endpoints.\n"
            "- `expected_status` — the HTTP status the API should return "
            "  (typically 400, 401, 403, 404, 422, or 429).\n\n"

            "## Hard rules\n"
            "1. Return **only** the JSON — no markdown fences, no prose outside "
            "the object.\n"
            "2. Every string field in `pre_request_script` / `post_request_script` "
            "must be valid JavaScript for the Postman Sandbox.\n"
            "3. Do NOT use `require()`, `eval()`, `fetch()`, or `XMLHttpRequest`.\n\n"

            "## Required JSON schema\n"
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
