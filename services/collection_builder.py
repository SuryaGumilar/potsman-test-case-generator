"""
Module 8 — CollectionBuilder

Assembles a complete Postman Collection v2.1.0 JSON from the generated
test cases and environment data.

Spec reference:
https://schema.getpostman.com/json/collection/v2.1.0/collection.json
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from models.llm import GeneratedTestCase

logger = logging.getLogger(__name__)

# Postman Collection schema identifier
_SCHEMA_URL = (
    "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
)

# Maps lowercase HTTP method to Postman-style uppercase
_METHOD_MAP = {
    "get": "GET",
    "post": "POST",
    "put": "PUT",
    "patch": "PATCH",
    "delete": "DELETE",
    "head": "HEAD",
    "options": "OPTIONS",
    "trace": "TRACE",
}

# Pattern to detect path-template variables: {varName}
_PATH_VAR_RE = re.compile(r"\{(\w+)\}")


class CollectionBuilder:
    """
    Builds a Postman Collection v2.1.0-compliant JSON dict from generated
    test cases.

    Items are organised into **folders by tag / resource prefix**, and
    each item carries:

    - A properly structured ``request`` (method, URL, headers, body).
    - An ``event`` array with ``prerequest`` and ``test`` scripts.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        collection_name: str,
        test_cases: list[GeneratedTestCase],
        environment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Build the full Postman Collection dict.

        Parameters
        ----------
        collection_name : str
            The ``info.name`` for the collection.
        test_cases : list[GeneratedTestCase]
            All generated test cases to include.
        environment : dict[str, Any] | None
            Optional environment dict (used to extract ``base_url``
            for the URL host segment).

        Returns
        -------
        dict[str, Any]
            A Postman Collection v2.1.0 JSON-compatible dict.
        """
        base_url = self._resolve_base_url(environment)

        # Group items into folders
        folders: dict[str, list[dict[str, Any]]] = {}
        ungrouped: list[dict[str, Any]] = []

        for tc in test_cases:
            item = self._build_item(tc, base_url)
            folder_name = self._folder_name(tc)
            if folder_name:
                folders.setdefault(folder_name, []).append(item)
            else:
                ungrouped.append(item)

        # Assemble top-level item list (folders first, then ungrouped)
        top_items: list[dict[str, Any]] = []
        for fname, fitems in sorted(folders.items()):
            top_items.append({
                "name": fname,
                "item": fitems,
            })
        top_items.extend(ungrouped)

        collection: dict[str, Any] = {
            "info": self._create_info_block(collection_name),
            "item": top_items,
        }

        logger.info(
            "Built Postman Collection '%s' with %d items in %d folders.",
            collection_name,
            len(test_cases),
            len(folders),
        )
        return collection

    # ------------------------------------------------------------------
    # Info block
    # ------------------------------------------------------------------

    def _create_info_block(self, name: str) -> dict[str, Any]:
        """Build the ``info`` section of the collection."""
        return {
            "_postman_id": str(uuid.uuid4()),
            "name": name,
            "description": (
                "Generated Postman test cases collection"
            ),
            "schema": _SCHEMA_URL,
        }

    # ------------------------------------------------------------------
    # Item assembly
    # ------------------------------------------------------------------

    def _build_item(
        self, test_case: GeneratedTestCase, base_url: str
    ) -> dict[str, Any]:
        """Convert a single ``GeneratedTestCase`` into a Postman ``item``."""
        method = _METHOD_MAP.get(
            test_case.endpoint_method.lower(), test_case.endpoint_method.upper()
        )
        path = test_case.endpoint_path

        item: dict[str, Any] = {
            "name": f"{method} {path}",
            "request": self._build_request(method, path, base_url),
            "response": [],
        }

        # Attach event scripts
        events: list[dict[str, Any]] = []
        if test_case.test_output.pre_request_script:
            events.append(
                self._build_event(
                    "prerequest", test_case.test_output.pre_request_script
                )
            )
        if test_case.test_output.post_request_script:
            events.append(
                self._build_event(
                    "test", test_case.test_output.post_request_script
                )
            )
        if events:
            item["event"] = events

        return item

    # ------------------------------------------------------------------
    # Request object
    # ------------------------------------------------------------------

    def _build_request(
        self, method: str, path: str, base_url: str
    ) -> dict[str, Any]:
        """
        Build a Postman ``request`` object with method, URL, and headers.

        Path-template variables (``{varName}`` or ``:varName``) are
        translated to Postman's ``{{varName}}`` double-curly-bracket
        syntax so that Postman can properly resolve them.
        """
        # Break path into segments, converting {var} or :var → {{var}}
        raw_segments = [s for s in path.strip("/").split("/") if s]
        url_segments: list[str] = []
        path_variables: list[dict[str, str]] = []

        for seg in raw_segments:
            match = _PATH_VAR_RE.fullmatch(seg)
            if match:
                # Segment is {varName}
                var_name = match.group(1)
                url_segments.append(f"{{{{{var_name}}}}}")
                path_variables.append({
                    "key": var_name,
                    "value": "",
                    "description": f"Path variable '{var_name}'",
                })
            elif seg.startswith(":"):
                # Segment is :varName
                var_name = seg[1:]
                url_segments.append(f"{{{{{var_name}}}}}")
                path_variables.append({
                    "key": var_name,
                    "value": "",
                    "description": f"Path variable '{var_name}'",
                })
            else:
                url_segments.append(seg)

        # Build the raw URL with {{var}} syntax for path variables
        postman_path = _PATH_VAR_RE.sub(r"{{\1}}", path)
        postman_path = re.sub(r":(\w+)", r"{{\1}}", postman_path)

        url_obj: dict[str, Any] = {
            "raw": f"{base_url}{postman_path}",
            "host": [base_url],
            "path": url_segments,
        }
        if path_variables:
            url_obj["variable"] = path_variables

        request: dict[str, Any] = {
            "method": method,
            "header": [],
            "url": url_obj,
        }

        # Add JSON content-type for methods that typically carry a body
        if method in ("POST", "PUT", "PATCH"):
            request["header"].append({
                "key": "Content-Type",
                "value": "application/json",
            })
            request["body"] = {
                "mode": "raw",
                "raw": "",
                "options": {
                    "raw": {
                        "language": "json",
                    },
                },
            }

        return request

    # ------------------------------------------------------------------
    # Event (script) objects
    # ------------------------------------------------------------------

    def _build_event(self, listen: str, script: str) -> dict[str, Any]:
        """
        Create a Postman ``event`` object.

        Parameters
        ----------
        listen : str
            ``"prerequest"`` or ``"test"``.
        script : str
            JavaScript source for the event.
        """
        return {
            "listen": listen,
            "script": {
                "id": str(uuid.uuid4()),
                "type": "text/javascript",
                "exec": script.splitlines(),
            },
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_base_url(environment: dict[str, Any] | None) -> str:
        """
        Always return the Postman variable placeholder ``{{base_url}}``
        so that every request in the collection references the
        environment variable rather than hard-coding the server URL.

        The actual server URL is stored inside the environment's
        ``base_url`` value and will be resolved by Postman at runtime.
        """
        return "{{base_url}}"

    @staticmethod
    def _folder_name(test_case: GeneratedTestCase) -> str:
        """
        Derive a folder name from the endpoint path.

        Uses the first non-variable path segment as the folder name.
        Falls back to empty string (ungrouped) for root-level endpoints.
        """
        segments = [
            s
            for s in test_case.endpoint_path.strip("/").split("/")
            if s and not _PATH_VAR_RE.fullmatch(s)
        ]
        if segments:
            # Capitalize for a nice folder label
            return segments[0].replace("-", " ").replace("_", " ").title()
        return ""
