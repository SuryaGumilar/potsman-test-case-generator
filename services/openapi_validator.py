"""
Module 1 — OpenAPIValidator

Validates that the uploaded file is a structurally sound OpenAPI 3.x
specification before any further processing takes place.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# HTTP methods that OpenAPI 3.x recognises at the path-item level
_VALID_HTTP_METHODS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
)


class OpenAPIValidator:
    """
    Validates raw spec content against OpenAPI 3.x structural requirements.

    Checks performed (in order):
    1. Root must be a ``dict``.
    2. ``openapi`` field present and in the ``3.x.x`` range.
    3. ``info`` block present with a ``title`` and ``version``.
    4. ``paths`` block present and is a dict.
    5. Each path starts with ``/``.
    6. Each path item contains only valid HTTP method keys
       (plus allowed non-method keys like ``summary``, ``parameters``, etc.).
    7. Each operation has a ``responses`` mapping.
    """

    # Non-method keys allowed at the path-item level per the spec
    _PATH_ITEM_EXTRAS = frozenset(
        {"summary", "description", "servers", "parameters", "$ref"}
    )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, spec: dict[str, Any]) -> None:
        """
        Run all validation checks on *spec*.

        Raises
        ------
        ValueError
            With a descriptive message on the first structural error found.
        """
        if not isinstance(spec, dict):
            raise ValueError(
                "Spec must be a JSON object (dict). "
                f"Got {type(spec).__name__}."
            )

        self._check_version(spec)
        self._check_info(spec)
        self._check_paths(spec)
        logger.info("OpenAPI spec validation passed.")

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    def _check_version(self, spec: dict[str, Any]) -> str:
        """
        Validate the ``openapi`` version field is present and 3.x.

        Returns the parsed version string on success.
        """
        version = spec.get("openapi")
        if version is None:
            raise ValueError(
                "Missing required top-level field 'openapi'. "
                "Is this an OpenAPI 3.x document?"
            )

        version_str = str(version).strip()

        # Accept 3.0.0 … 3.9.x  (covers 3.0 and 3.1 families)
        if not re.match(r"^3\.\d+\.\d+$", version_str):
            raise ValueError(
                f"Unsupported OpenAPI version '{version_str}'. "
                "Only OpenAPI 3.x.x is supported."
            )

        logger.debug("OpenAPI version: %s", version_str)
        return version_str

    def _check_info(self, spec: dict[str, Any]) -> None:
        """Ensure ``info`` exists and has required sub-fields."""
        info = spec.get("info")
        if not isinstance(info, dict):
            raise ValueError(
                "Missing or invalid top-level 'info' object. "
                "The 'info' field is required by the OpenAPI specification."
            )

        if not info.get("title"):
            raise ValueError(
                "The 'info.title' field is required but missing or empty."
            )

        if not info.get("version"):
            raise ValueError(
                "The 'info.version' field is required but missing or empty."
            )

    def _check_paths(self, spec: dict[str, Any]) -> None:
        """
        Validate the ``paths`` object and the structure of each path item
        and its operations.
        """
        paths = spec.get("paths")
        if paths is None:
            raise ValueError(
                "Missing required top-level 'paths' object."
            )

        if not isinstance(paths, dict):
            raise ValueError(
                f"'paths' must be a JSON object (dict). "
                f"Got {type(paths).__name__}."
            )

        for path, path_item in paths.items():
            self._validate_single_path(path, path_item)

    def _validate_single_path(
        self, path: str, path_item: Any
    ) -> None:
        """Validate a single path key and its path-item object."""
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(
                f"Invalid path '{path}': paths must be strings starting with '/'."
            )

        if not isinstance(path_item, dict):
            raise ValueError(
                f"Path item for '{path}' must be a JSON object. "
                f"Got {type(path_item).__name__}."
            )

        for key, operation in path_item.items():
            # Skip non-method keys that are valid at the path-item level
            if key in self._PATH_ITEM_EXTRAS:
                continue

            if key not in _VALID_HTTP_METHODS:
                raise ValueError(
                    f"Unknown key '{key}' in path item '{path}'. "
                    f"Expected an HTTP method or one of {sorted(self._PATH_ITEM_EXTRAS)}."
                )

            self._validate_operation(path, key, operation)

    def _validate_operation(
        self, path: str, method: str, operation: Any
    ) -> None:
        """Validate a single operation object (e.g. GET /users)."""
        if not isinstance(operation, dict):
            raise ValueError(
                f"Operation '{method.upper()} {path}' must be a JSON object. "
                f"Got {type(operation).__name__}."
            )

        if "responses" not in operation:
            raise ValueError(
                f"Operation '{method.upper()} {path}' is missing the required "
                "'responses' field."
            )

        responses = operation["responses"]
        if not isinstance(responses, dict):
            raise ValueError(
                f"'responses' in '{method.upper()} {path}' must be a JSON object. "
                f"Got {type(responses).__name__}."
            )
