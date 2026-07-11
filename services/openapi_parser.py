"""
Module 2 — OpenAPIParser

Parses a validated OpenAPI 3.x spec dict into a list of
``EndpointRepresentation`` objects.  Also extracts global server /
variable metadata for the EnvironmentBuilder.
"""

from __future__ import annotations

import logging
from typing import Any

from models.endpoint import (
    EndpointParameter,
    EndpointRepresentation,
    HttpMethod,
    ParameterLocation,
    SchemaObject,
)
from services.auth_resolver import AuthResolver

logger = logging.getLogger(__name__)

# Methods the parser will look for inside each path-item
_HTTP_METHODS = frozenset(m.value for m in HttpMethod)


class OpenAPIParser:
    """
    Transforms a raw OpenAPI spec into a flat list of typed endpoint models.

    Responsibilities:
    - Iterate ``paths`` and their HTTP methods.
    - Resolve ``$ref`` pointers to inline definitions (single-level + nested).
    - Merge path-level parameters into operation-level parameters.
    - Map parameters, request bodies, and response schemas to Pydantic models.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, spec: dict[str, Any]) -> list[EndpointRepresentation]:
        """
        Parse the full spec and return one ``EndpointRepresentation`` per
        (path, method) pair.

        Parameters
        ----------
        spec : dict[str, Any]
            A validated OpenAPI 3.x document.

        Returns
        -------
        list[EndpointRepresentation]
        """
        endpoints: list[EndpointRepresentation] = []
        paths: dict[str, Any] = spec.get("paths", {})

        # Global security (used as fallback when operation has none)
        global_security: list[dict[str, list[str]]] = spec.get("security", [])

        # Build a resolver from the spec-level securitySchemes
        security_schemes: dict[str, Any] = (
            spec.get("components", {}).get("securitySchemes", {})
        )
        auth_resolver = AuthResolver(security_schemes)

        for path, path_item in paths.items():
            if not isinstance(path_item, dict):
                logger.warning("Skipping non-dict path item: %s", path)
                continue

            # Resolve a top-level $ref on the path item itself
            path_item = self._maybe_resolve(path_item, spec)

            # Path-level parameters apply to every operation in this path
            path_params_raw: list[dict[str, Any]] = path_item.get("parameters", [])

            for method_str in _HTTP_METHODS:
                operation = path_item.get(method_str)
                if operation is None:
                    continue

                operation = self._maybe_resolve(operation, spec)

                try:
                    ep = self._build_endpoint(
                        path=path,
                        method=method_str,
                        operation=operation,
                        path_params_raw=path_params_raw,
                        global_security=global_security,
                        spec=spec,
                        auth_resolver=auth_resolver,
                    )
                    endpoints.append(ep)
                except Exception:
                    logger.exception(
                        "Failed to parse operation %s %s — skipping.",
                        method_str.upper(),
                        path,
                    )

        logger.info("Parsed %d endpoints from spec.", len(endpoints))
        return endpoints

    # ------------------------------------------------------------------
    # Endpoint assembly
    # ------------------------------------------------------------------

    def _build_endpoint(
        self,
        path: str,
        method: str,
        operation: dict[str, Any],
        path_params_raw: list[dict[str, Any]],
        global_security: list[dict[str, list[str]]],
        spec: dict[str, Any],
        auth_resolver: AuthResolver,
    ) -> EndpointRepresentation:
        """Assemble a single ``EndpointRepresentation`` from raw dicts."""

        # Merge path-level + operation-level params (operation wins on conflict)
        merged_params = self._merge_parameters(
            path_params_raw,
            operation.get("parameters", []),
            spec,
        )

        endpoint_security = operation.get("security", global_security)

        return EndpointRepresentation(
            path=path,
            method=HttpMethod(method),
            operation_id=operation.get("operationId"),
            summary=operation.get("summary"),
            description=operation.get("description"),
            tags=operation.get("tags", []),
            parameters=merged_params,
            request_body=self._parse_request_body(
                operation.get("requestBody"), spec
            ),
            responses=self._parse_responses(
                operation.get("responses", {}), spec
            ),
            security=endpoint_security,
            auth_schemes=auth_resolver.resolve(endpoint_security),
        )

    # ------------------------------------------------------------------
    # $ref resolution
    # ------------------------------------------------------------------

    def _resolve_ref(self, ref: str, spec: dict[str, Any]) -> dict[str, Any]:
        """
        Resolve a ``$ref`` string (e.g. ``#/components/schemas/Pet``) to
        its target dict within *spec*.

        Only JSON-pointer ``#/…`` references are supported (no external
        file refs).

        Raises
        ------
        ValueError
            If the pointer cannot be resolved.
        """
        if not ref.startswith("#/"):
            raise ValueError(
                f"External $ref '{ref}' is not supported. "
                "Only local '#/...' references are handled."
            )

        parts = ref.lstrip("#/").split("/")
        current: Any = spec
        for part in parts:
            # JSON-pointer escapes: ~1 → /, ~0 → ~
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, dict):
                current = current.get(part)
            else:
                current = None

            if current is None:
                raise ValueError(
                    f"Could not resolve $ref '{ref}': "
                    f"key '{part}' not found."
                )

        if not isinstance(current, dict):
            raise ValueError(
                f"$ref '{ref}' resolved to a non-object "
                f"({type(current).__name__})."
            )

        return current

    def _maybe_resolve(
        self, obj: dict[str, Any], spec: dict[str, Any]
    ) -> dict[str, Any]:
        """If *obj* contains a ``$ref``, resolve it; otherwise return as-is."""
        ref = obj.get("$ref")
        if ref is not None:
            return self._resolve_ref(ref, spec)
        return obj

    # ------------------------------------------------------------------
    # Parameter handling
    # ------------------------------------------------------------------

    def _parse_single_parameter(
        self, raw: dict[str, Any], spec: dict[str, Any]
    ) -> EndpointParameter:
        """Convert a single raw parameter dict to an ``EndpointParameter``."""
        raw = self._maybe_resolve(raw, spec)

        schema = raw.get("schema", {})
        if isinstance(schema, dict):
            schema = self._maybe_resolve(schema, spec)

        return EndpointParameter(
            name=raw["name"],
            location=ParameterLocation(raw["in"]),
            required=raw.get("required", raw["in"] == "path"),
            schema_type=schema.get("type") if isinstance(schema, dict) else None,
            description=raw.get("description"),
            example=raw.get("example", schema.get("example") if isinstance(schema, dict) else None),
        )

    def _merge_parameters(
        self,
        path_params: list[dict[str, Any]],
        op_params: list[dict[str, Any]],
        spec: dict[str, Any],
    ) -> list[EndpointParameter]:
        """
        Merge path-level and operation-level parameters.

        Operation-level params override path-level params with the same
        (name, in) combination, per the OpenAPI spec.
        """
        seen: dict[tuple[str, str], EndpointParameter] = {}

        for raw in path_params:
            resolved = self._maybe_resolve(raw, spec)
            key = (resolved.get("name", ""), resolved.get("in", ""))
            try:
                seen[key] = self._parse_single_parameter(resolved, spec)
            except Exception:
                logger.warning("Skipping unparsable path-level parameter: %s", raw)

        for raw in op_params:
            resolved = self._maybe_resolve(raw, spec)
            key = (resolved.get("name", ""), resolved.get("in", ""))
            try:
                seen[key] = self._parse_single_parameter(resolved, spec)
            except Exception:
                logger.warning("Skipping unparsable operation parameter: %s", raw)

        return list(seen.values())

    # ------------------------------------------------------------------
    # Request body
    # ------------------------------------------------------------------

    def _parse_request_body(
        self, raw_body: dict[str, Any] | None, spec: dict[str, Any]
    ) -> SchemaObject | None:
        """Parse a request body into a ``SchemaObject`` or ``None``."""
        if raw_body is None:
            return None

        raw_body = self._maybe_resolve(raw_body, spec)
        content: dict[str, Any] = raw_body.get("content", {})

        # Prefer application/json, then fall back to first available
        for media_type in ("application/json", "application/xml", "*/*"):
            media_obj = content.get(media_type)
            if media_obj is not None:
                schema = self._maybe_resolve(media_obj.get("schema", {}), spec)
                return SchemaObject(raw=schema, content_type=media_type)

        # Fallback: take whatever is there
        if content:
            first_type = next(iter(content))
            media_obj = content[first_type]
            schema = self._maybe_resolve(media_obj.get("schema", {}), spec)
            return SchemaObject(raw=schema, content_type=first_type)

        return None

    # ------------------------------------------------------------------
    # Responses
    # ------------------------------------------------------------------

    def _parse_responses(
        self, raw_responses: dict[str, Any], spec: dict[str, Any]
    ) -> dict[str, SchemaObject]:
        """Parse the ``responses`` mapping into ``{status_code: SchemaObject}``."""
        result: dict[str, SchemaObject] = {}

        for status_code, response_obj in raw_responses.items():
            try:
                response_obj = self._maybe_resolve(response_obj, spec)
                content: dict[str, Any] = response_obj.get("content", {})

                if not content:
                    # No body — store an empty SchemaObject so we still
                    # track that this status code exists
                    result[str(status_code)] = SchemaObject(raw={})
                    continue

                # Same preference order as request body
                for media_type in ("application/json", "application/xml", "*/*"):
                    media_obj = content.get(media_type)
                    if media_obj is not None:
                        schema = self._maybe_resolve(
                            media_obj.get("schema", {}), spec
                        )
                        result[str(status_code)] = SchemaObject(
                            raw=schema, content_type=media_type
                        )
                        break
                else:
                    first_type = next(iter(content))
                    media_obj = content[first_type]
                    schema = self._maybe_resolve(
                        media_obj.get("schema", {}), spec
                    )
                    result[str(status_code)] = SchemaObject(
                        raw=schema, content_type=first_type
                    )

            except Exception:
                logger.warning(
                    "Could not parse response for status %s — skipping.",
                    status_code,
                )

        return result
