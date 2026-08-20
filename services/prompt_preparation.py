"""
Transforms an ``EndpointRepresentation`` into a structured prompt
consisting of a **system message** (role + output format) and a
**user message** (endpoint context) ready for the OpenAI chat-completions
API shape.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from models.auth import ResolvedAuthScheme
from models.endpoint import EndpointRepresentation, ParameterLocation
from services.endpoint_sorter import EndpointSorter

logger = logging.getLogger(__name__)

_sorter = EndpointSorter()

# Maximum nesting depth to include when serialising schemas into the prompt.
# Objects/arrays beyond this depth are replaced with a placeholder so that
# the total prompt size stays within the gateway's payload limit.
MAX_SCHEMA_DEPTH: int = 3


def _truncate_schema(obj: Any, depth: int = 0) -> Any:
    """
    Recursively limit the depth of a JSON-serialisable structure.

    - Dicts beyond *MAX_SCHEMA_DEPTH* are replaced with ``"{ ... truncated ... }"``.
    - Lists are capped to their first element so the LLM still sees the item shape.

    Parameters
    ----------
    obj:
        Any JSON-serialisable value.
    depth:
        Current recursion depth (callers should leave this at the default 0).
    """
    if depth >= MAX_SCHEMA_DEPTH:
        if isinstance(obj, dict):
            return "{ ... truncated ... }"
        if isinstance(obj, list):
            return ["[ ... truncated ... ]"]
        return obj

    if isinstance(obj, dict):
        return {k: _truncate_schema(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        if not obj:
            return []
        # Keep only the first item so the LLM still sees the element shape.
        return [_truncate_schema(obj[0], depth + 1)]
    return obj

# JSON-Schema that the LLM must follow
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
                    "type": ["object", "array"],
                    "description": (
                        "A concrete, valid JSON request body. "
                        "Use a JSON object {} for object-body endpoints, "
                        "a JSON array [] for endpoints whose body schema is an array, "
                        "or an empty object {} for endpoints with no body (GET, DELETE, etc.)."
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
                "required": ["description", "payload", "expected_status"],
                "additionalProperties": False,
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "One sentence explaining what makes this input invalid.",
                    },
                    "payload": {
                        "description": (
                            "The bad-input request body dict, or null for "
                            "endpoints with no body or when only parameters are mutated."
                        ),
                    },
                    "path_params": {
                        "type": ["object", "null"],
                        "description": (
                            "Path parameter values for this scenario. "
                            "Keys MUST be parameter names whose 'In' column is 'path' "
                            "(i.e. they appear as {name} in the URL template). "
                            "INCLUDE ALL path parameters declared for this endpoint — "
                            "set the one being tested to an invalid value, and set every "
                            "other path parameter to a valid example value from the Parameters table. "
                            "Example (testing invalid order_id, user_id is valid): "
                            "{\"user_id\": 42, \"order_id\": -1}. "
                            "Set to null ONLY when the scenario does not involve path parameters at all."
                        ),
                    },
                    "query_params": {
                        "type": ["object", "null"],
                        "description": (
                            "Query parameter values for this scenario. "
                            "Keys MUST be parameter names whose 'In' column is 'query'. "
                            "INCLUDE ALL query parameters declared for this endpoint — "
                            "set the one being tested to an invalid value, and set every "
                            "other query parameter to a valid example value from the Parameters table. "
                            "Example (testing invalid page, limit is valid): "
                            "{\"page\": -1, \"limit\": 10}. "
                            "Set to null ONLY when the scenario does not involve query parameters at all."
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

    # Public API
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
            user_prompt += self._auth_token_instructions(endpoint.auth_schemes)
            logger.info(
                "Injected auth-token-saving instructions for %s %s.",
                endpoint.method.value.upper(),
                endpoint.path,
            )

        return (
            self._build_system_prompt(),
            user_prompt,
        )

    # Auth-specific prompt addendum
    @staticmethod
    def _auth_token_instructions(
        auth_schemes: list[ResolvedAuthScheme] | None = None,
    ) -> str:
        """
        Return additional prompt text instructing the LLM to extract the
        auth token(s) from the response and persist them via
        ``pm.environment.set`` so that downstream requests can reference
        the Postman variables automatically.

        The instructions are generated dynamically based on the schemes
        that downstream endpoints actually use, so variable names always
        match exactly.
        """
        # Build per-scheme saving snippets
        saving_snippets: list[str] = []

        # Determine which env-var names are needed for downstream auth
        if auth_schemes:
            for scheme in auth_schemes:
                # Only bearer, oauth2, oidc are typically returned by a login
                # endpoint; others (apiKey, basic) are pre-shared credentials.
                if scheme.auth_type in ("bearer", "oauth2", "openidconnect"):
                    var = scheme.env_var_name
                    saving_snippets.append(
                        f'if (token) {{ pm.environment.set("{var}", token); }}'
                    )
        else:
            # Fallback: no downstream scheme info — save to canonical names
            saving_snippets = [
                'if (token) { pm.environment.set("bearer_token", token); }',
            ]

        token_saving = "\n".join(saving_snippets) if saving_snippets else (
            'if (token) { pm.environment.set("bearer_token", token); }'
        )

        return (
            "\n\n### Authentication Token Handling (MANDATORY)\n"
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
            f"{token_saving}\n"
            "```\n\n"
            "4. Combine this with the usual `pm.test()` status-code and\n"
            "   schema assertions — do NOT omit the assertions.\n"
        )

    # System prompt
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
            "  endpoints with no body (GET, DELETE, etc.). Use a JSON **array** "
            "  `[]` when the endpoint's request body schema is an array "
            "  (e.g. `POST /users/batch` that accepts a list of user objects).\n"
            "- `pre_request_script` — JavaScript run BEFORE the request is sent.\n"
            "  * Set up dynamic variables with `pm.variables.set(...)`.\n"
            "  * Path variables (e.g. `{{user_id}}`) are already stored in the\n"
            "    environment by a previous request — do NOT hardcode IDs.\n"
            "  * Query parameters are pre-wired as `{{name}}` placeholders in\n"
            "    the request URL.  Set their values with\n"
            "    `pm.variables.set(\"name\", value)` in this script — do NOT use\n"
            "    `pm.environment.set` for query params or they will not appear\n"
            "    in the URL sent by Postman.\n"
            "  * The `Authorization` header is already set structurally for\n"
            "    endpoints that require auth — do NOT add it in the script.\n"
            "  * Return empty string `\"\"` if nothing needs setting up.\n"
            "- `post_request_script` — JavaScript run AFTER the response.\n"
            "  * Must include `pm.test()` assertions for:\n"
            "    – The expected success status code.\n"
            "    – Response body shape / key fields.\n"
            "    – When relevant, assert the Content-Type header using to.include() and choose the appropriate expected media type based on the endpoint context or response.\n"
            "  * **Variable naming — CRITICAL**: when persisting values for\n"
            "    downstream requests use `pm.environment.set(\"key\", value)` where\n"
            "    the key name MUST match exactly:\n"
            "    – Auth/bearer tokens: always use the key `\"token\"`.\n"
            "    – Path-variable IDs: use the exact path parameter name from\n"
            "      the dependent endpoint (e.g. store `user_id` if a later\n"
            "      endpoint uses `/users/{user_id}`).\n"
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
            "#### Targeting parameters vs. request body\n"
            "Negative tests must target the right location depending on the endpoint.\n"
            "Use the **'In'** column in the Parameters table to decide which field to populate:\n\n"
            "- **`path_params`** — for parameters whose 'In' = `path` "
            "  (they appear as `{name}` in the URL template, e.g. `/users/{user_id}`). "
            "  Set the targeted param to an invalid value (e.g. non-numeric ID, negative integer); "
            "  set ALL other path params to their valid example values.\n"
            "- **`query_params`** — for parameters whose 'In' = `query` "
            "  (appended after `?` in the URL, e.g. `?page=1`). "
            "  Set the targeted param to an invalid value (e.g. negative number, empty string, wrong type); "
            "  set ALL other query params to their valid example values.\n"
            "- **`payload`** — for the JSON request body (POST, PUT, PATCH). "
            "  Mutate with wrong types, missing required fields, or out-of-range values.\n\n"
            "Rules per endpoint type:\n"
            "- **Body-only endpoints** (POST, PUT, PATCH with no notable params): "
            "  mutate `payload`; set `path_params` and `query_params` to `null`.\n"
            "- **Param-only endpoints** (GET, DELETE, etc.): `payload` MUST be `null`. "
            "  Populate `path_params` and/or `query_params` as appropriate.\n"
            "- **Mixed endpoints** (body + notable params): mix scenarios — some mutating "
            "  the body, some mutating params, and optionally some mutating both.\n\n"
            "Each entry MUST have:\n"
            "- `description` — one sentence explaining what makes this input invalid.\n"
            "- `payload` — the bad-input request body dict, or `null`.\n"
            "- `path_params` — dict containing **ALL** path params (invalid target + valid others), or `null` if not applicable.\n"
            "- `query_params` — dict containing **ALL** query params (invalid target + valid others), or `null` if not applicable.\n"
            "- `expected_status` — the HTTP status the API should return "
            "  (typically 400, 401, 403, 404, 422, or 429).\n\n"
            "> **CRITICAL**: Never put path-parameter names in `query_params` or vice versa. "
            "  Always check the 'In' column in the Parameters table.\n"
            "> **CRITICAL**: When `path_params` or `query_params` is not null, it MUST contain "
            "  ALL parameters of that type declared for the endpoint — not just the invalid one. "
            "  Use valid example values from the Parameters table for the untouched ones.\n\n"

            "## Hard rules\n"
            "1. Return **only** the JSON — no markdown fences, no prose outside "
            "the object.\n"
            "2. Every string field in `pre_request_script` / `post_request_script` "
            "must be valid JavaScript for the Postman Sandbox.\n"
            "3. Do NOT use `require()`, `eval()`, `fetch()`, or `XMLHttpRequest`.\n"
            "4. **JSON encoding — CRITICAL**: `pre_request_script` and "
            "`post_request_script` are JSON string values. Inside a JSON string "
            r'every double-quote character MUST be escaped as `\"` '
            r"(backslash + double-quote). For example, the JavaScript snippet "
            r'`pm.test("ok", ...)` must appear in the JSON as `pm.test(\"ok\", ...)`. '
            "Failing to escape quotes produces invalid JSON and your response will be rejected.\n"
            r"5. **No bare newlines inside JSON strings**: represent line breaks "
            r"with the two-character sequence `\n` (backslash + n), not an "
            "actual newline character.\n\n"

            "## Required JSON schema\n"
            f"```json\n{schema_str}\n```"
        )

    # User prompt (endpoint context)
    def _format_endpoint_context(
        self, endpoint: "EndpointRepresentation"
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

        # Auth schemes
        if endpoint.auth_schemes:
            sections.append("\n### Authentication (already injected into request)")
            lines: list[str] = []
            for scheme in endpoint.auth_schemes:
                if scheme.auth_type == "api_key_query":
                    lines.append(
                        f"- **{scheme.scheme_name}** ({scheme.auth_type}): "
                        f"query param `{scheme.query_param_name}` = "
                        f"`{scheme.postman_value_template}` "
                        f"(env var: `{scheme.env_var_name}`)"
                    )
                else:
                    lines.append(
                        f"- **{scheme.scheme_name}** ({scheme.auth_type}): "
                        f"header `{scheme.header_name}: {scheme.postman_value_template}` "
                        f"(env var: `{scheme.env_var_name}`)"
                    )
            sections.append("\n".join(lines))

        # Parameters
        if endpoint.parameters:
            sections.append("\n### Parameters")
            sections.append(self._format_parameters(endpoint))

        # Request body
        if endpoint.request_body:
            sections.append("\n### Request Body")
            sections.append(
                f"**Content-Type:** {endpoint.request_body.content_type}"
            )
            trimmed_body = _truncate_schema(endpoint.request_body.raw)
            sections.append(
                "```json\n"
                + json.dumps(trimmed_body, indent=2)
                + "\n```"
            )

        # Responses
        if endpoint.responses:
            sections.append("\n### Responses")
            for status_code, schema_obj in endpoint.responses.items():
                sections.append(f"\n**{status_code}** ({schema_obj.content_type})")
                if schema_obj.raw:
                    trimmed_response = _truncate_schema(schema_obj.raw)
                    sections.append(
                        "```json\n"
                        + json.dumps(trimmed_response, indent=2, default=str)
                        + "\n```"
                    )

        # Security
        if endpoint.security:
            sections.append("\n### Security Requirements")
            sections.append(json.dumps(endpoint.security, indent=2))

        return "\n".join(sections)

    # Helpers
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
