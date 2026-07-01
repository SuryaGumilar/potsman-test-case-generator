"""
Module 3 — EndpointSorter

Sorts parsed endpoints so that dependent operations are processed in a
logical order.  Two-level sort:

1. **Primary** — group by the first tag (or path prefix if untagged).
2. **Secondary** — within each group, order by CRUD convention:
   POST → GET (list) → GET (detail) → PUT → PATCH → DELETE → HEAD/OPTIONS/TRACE.
"""

from __future__ import annotations

import re
import logging

from models.endpoint import EndpointRepresentation, HttpMethod

logger = logging.getLogger(__name__)

# Numeric priority for CRUD ordering (lower = earlier)
_METHOD_PRIORITY: dict[HttpMethod, int] = {
    HttpMethod.POST: 0,
    HttpMethod.GET: 1,
    HttpMethod.PUT: 2,
    HttpMethod.PATCH: 3,
    HttpMethod.DELETE: 4,
    HttpMethod.HEAD: 5,
    HttpMethod.OPTIONS: 6,
    HttpMethod.TRACE: 7,
}

# Matches a path-template variable segment like ``{user_id}``
_PATH_VAR_RE = re.compile(r"\{[^}]+\}")


class EndpointSorter:
    """
    Produces a deterministic, human-friendly ordering of endpoints
    suitable for sequential test execution in Postman.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sort(
        self, endpoints: list[EndpointRepresentation]
    ) -> list[EndpointRepresentation]:
        """
        Return a new list of endpoints sorted by tag then CRUD order.

        Parameters
        ----------
        endpoints : list[EndpointRepresentation]
            Unsorted endpoints from the parser.

        Returns
        -------
        list[EndpointRepresentation]
            Endpoints reordered for logical test execution.
        """
        sorted_eps = sorted(endpoints, key=self._sort_key)
        logger.info(
            "Sorted %d endpoints into logical execution order.", len(sorted_eps)
        )
        return sorted_eps

    # ------------------------------------------------------------------
    # Sort key
    # ------------------------------------------------------------------

    def _sort_key(
        self, endpoint: EndpointRepresentation
    ) -> tuple[str, int, int, str]:
        """
        Build a composite sort key:

        ``(group, method_priority, detail_flag, path)``

        - **group**: first tag or the base resource path.
        - **method_priority**: CRUD order from ``_METHOD_PRIORITY``.
        - **detail_flag**: 0 for collection paths (``/pets``),
          1 for detail paths (``/pets/{id}``).  Ensures list-endpoints
          come before detail-endpoints within the same method.
        - **path**: alphabetical tiebreaker.
        """
        group = self._group_key(endpoint)
        priority = _METHOD_PRIORITY.get(endpoint.method, 99)
        detail = self._detail_flag(endpoint)
        return (group, priority, detail, endpoint.path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _group_key(self, endpoint: EndpointRepresentation) -> str:
        """
        Return a grouping key — the first tag if available, otherwise
        the first non-variable path segment (the "resource").

        Examples
        --------
        - Tags ``["Pets"]`` → ``"pets"``
        - Path ``/api/v1/users/{id}`` with no tags → ``"users"``
        """
        if endpoint.tags:
            return endpoint.tags[0].lower()

        # Fall back to the first meaningful path segment
        segments = [
            s for s in endpoint.path.strip("/").split("/")
            if s and not _PATH_VAR_RE.fullmatch(s)
        ]
        return segments[0].lower() if segments else ""

    @staticmethod
    def _detail_flag(endpoint: EndpointRepresentation) -> int:
        """
        Return ``1`` if the path ends with a template variable
        (e.g. ``/pets/{petId}``), indicating a detail / single-resource
        endpoint.  Otherwise ``0``.
        """
        last_segment = endpoint.path.rstrip("/").rsplit("/", 1)[-1]
        return 1 if _PATH_VAR_RE.fullmatch(last_segment) else 0

    # ------------------------------------------------------------------
    # Optional: explicit grouping (useful for debugging / display)
    # ------------------------------------------------------------------

    def group_by_resource(
        self, endpoints: list[EndpointRepresentation]
    ) -> dict[str, list[EndpointRepresentation]]:
        """
        Group endpoints by their computed group key.

        Returns
        -------
        dict[str, list[EndpointRepresentation]]
            Tag/resource → list of endpoints in that group.
        """
        groups: dict[str, list[EndpointRepresentation]] = {}
        for ep in endpoints:
            key = self._group_key(ep)
            groups.setdefault(key, []).append(ep)
        return groups
