"""
Module 4 — EnvironmentBuilder

Constructs a Postman Environment JSON that accompanies the generated
collection, pre-populating variables like ``base_url``, auth tokens,
and any spec-level ``servers`` entries.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any
from urllib.parse import urlparse

from models.endpoint import EndpointRepresentation

logger = logging.getLogger(__name__)

# Matches template variables in server URLs, e.g. {port}, {basePath}
_SERVER_VAR_RE = re.compile(r"\{(\w+)\}")
# Matches path template variables, e.g. {user_id}
_PATH_VAR_RE = re.compile(r"\{(\w+)\}")


class EnvironmentBuilder:
    """
    Builds the Postman Environment variable set from the spec metadata
    and parsed endpoints.

    The generated environment conforms to the Postman Environment v2 schema:
    https://schema.postman.com/collection/latest/docs/index.html
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        spec: dict[str, Any],
        endpoints: list[EndpointRepresentation],
    ) -> dict[str, Any]:
        """
        Generate a Postman Environment dict.

        Parameters
        ----------
        spec : dict[str, Any]
            The original OpenAPI spec (used for ``servers``, ``info``, etc.).
        endpoints : list[EndpointRepresentation]
            Parsed endpoints — used to infer path-level variables.

        Returns
        -------
        dict[str, Any]
            A Postman Environment JSON-compatible dict.
        """
        env_name = spec.get("info", {}).get("title", "API") + " Environment"

        values: list[dict[str, Any]] = []

        # 1. base_url from servers
        base_url = self._extract_base_url(spec)
        values.append(self._make_variable("base_url", base_url, enabled=True))

        # 2. Server-level template variables (e.g. {port}, {basePath})
        values.extend(self._extract_server_variables(spec))

        # 3. Path-template variables inferred from endpoints
        values.extend(self._infer_path_variables(endpoints))

        # 4. Common auth placeholders
        values.extend(self._auth_placeholders(spec))

        # Deduplicate by variable name (first wins)
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for v in values:
            if v["key"] not in seen:
                seen.add(v["key"])
                deduped.append(v)

        environment: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "name": env_name,
            "values": deduped,
            "_postman_variable_scope": "environment",
        }

        logger.info(
            "Built environment '%s' with %d variables.",
            env_name,
            len(deduped),
        )
        return environment

    # ------------------------------------------------------------------
    # Server / base URL extraction
    # ------------------------------------------------------------------

    def _extract_base_url(self, spec: dict[str, Any]) -> str:
        """
        Pull the first ``servers[].url`` or fall back to a sensible default.

        If the server URL contains template variables (e.g.
        ``https://{host}:{port}/v1``), they are replaced with
        ``{{variable}}`` Postman syntax so the environment can fill them in.
        """
        servers = spec.get("servers", [])

        if not servers:
            logger.warning(
                "No 'servers' array in spec — defaulting base_url to "
                "'http://localhost:3000'."
            )
            return "http://localhost:3000"

        raw_url: str = servers[0].get("url", "http://localhost:3000")

        # Replace OpenAPI {var} syntax with Postman {{var}} syntax
        raw_url = _SERVER_VAR_RE.sub(r"{{\1}}", raw_url)

        # Strip trailing slash for consistency
        return raw_url.rstrip("/")

    def _extract_server_variables(
        self, spec: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """
        Extract declared ``servers[].variables`` into Postman env variables.

        Each server variable becomes an environment entry with its default
        value (or enum[0] if no default is set).
        """
        variables: list[dict[str, Any]] = []
        servers = spec.get("servers", [])

        for server in servers:
            server_vars: dict[str, Any] = server.get("variables", {})
            for var_name, var_def in server_vars.items():
                default = var_def.get("default", "")
                if not default and "enum" in var_def:
                    default = var_def["enum"][0] if var_def["enum"] else ""

                description = var_def.get("description", "")
                variables.append(
                    self._make_variable(
                        key=var_name,
                        value=str(default),
                        enabled=True,
                        description=description,
                    )
                )

        return variables

    # ------------------------------------------------------------------
    # Path-variable inference
    # ------------------------------------------------------------------

    def _infer_path_variables(
        self, endpoints: list[EndpointRepresentation]
    ) -> list[dict[str, Any]]:
        """
        Scan endpoint paths for ``{variable}`` segments and create
        placeholder environment entries.
        """
        seen: set[str] = set()
        variables: list[dict[str, Any]] = []

        for ep in endpoints:
            for match in _PATH_VAR_RE.finditer(ep.path):
                var_name = match.group(1)
                if var_name not in seen:
                    seen.add(var_name)
                    variables.append(
                        self._make_variable(
                            key=var_name,
                            value="",
                            enabled=True,
                            description=f"Path variable from {ep.path}",
                        )
                    )

        return variables

    # ------------------------------------------------------------------
    # Auth placeholders
    # ------------------------------------------------------------------

    def _auth_placeholders(
        self, spec: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """
        Inspect ``components.securitySchemes`` and create convenient
        placeholder variables for common auth patterns.
        """
        placeholders: list[dict[str, Any]] = []
        schemes: dict[str, Any] = (
            spec.get("components", {}).get("securitySchemes", {})
        )

        for scheme_name, scheme_def in schemes.items():
            scheme_type = scheme_def.get("type", "")

            if scheme_type == "http":
                http_scheme = scheme_def.get("scheme", "").lower()
                if http_scheme == "bearer":
                    placeholders.append(
                        self._make_variable(
                            "bearer_token",
                            "",
                            description=f"Bearer token for '{scheme_name}' auth.",
                        )
                    )
                elif http_scheme == "basic":
                    placeholders.append(
                        self._make_variable(
                            "basic_username",
                            "",
                            description=f"Username for '{scheme_name}' basic auth.",
                        )
                    )
                    placeholders.append(
                        self._make_variable(
                            "basic_password",
                            "",
                            description=f"Password for '{scheme_name}' basic auth.",
                        )
                    )

            elif scheme_type == "apiKey":
                key_name = scheme_def.get("name", scheme_name)
                placeholders.append(
                    self._make_variable(
                        f"api_key_{key_name}",
                        "",
                        description=(
                            f"API key for '{scheme_name}' "
                            f"(sent in {scheme_def.get('in', 'header')})."
                        ),
                    )
                )

            elif scheme_type == "oauth2":
                placeholders.append(
                    self._make_variable(
                        "oauth2_access_token",
                        "",
                        description=f"OAuth2 access token for '{scheme_name}'.",
                    )
                )

        return placeholders

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_variable(
        key: str,
        value: str = "",
        *,
        enabled: bool = True,
        description: str = "",
    ) -> dict[str, Any]:
        """Create a single Postman environment variable entry."""
        entry: dict[str, Any] = {
            "key": key,
            "value": value,
            "type": "default",
            "enabled": enabled,
        }
        if description:
            entry["description"] = description
        return entry
