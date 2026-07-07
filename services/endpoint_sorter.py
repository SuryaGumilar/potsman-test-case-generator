"""
Module 3 — EndpointSorter

Sorts parsed endpoints so that dependent operations are processed in a
logical order.  Three-level sort:

0. **Auth-first** — authentication / login endpoints are always placed at
   the very top so that tokens are available for all subsequent requests.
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

# Keywords (lowercase) that signal an endpoint is authentication-related.
# Matched against the path, operationId, tags, and summary.
_AUTH_KEYWORDS: set[str] = {
    "login", "signin", "sign-in", "sign_in",
    "token", "tokens",
    "authenticate", "authentication", "auth",
    "oauth", "authorize", "authorise",
    "session", "sessions",
}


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
        Return a new list of endpoints sorted with auth/login endpoints
        first, then by tag and CRUD order.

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

        auth_count = sum(1 for ep in sorted_eps if self._is_auth_endpoint(ep))
        if auth_count:
            logger.info(
                "Prioritised %d auth endpoint(s) to run first.", auth_count
            )

        logger.info(
            "Sorted %d endpoints into logical execution order.", len(sorted_eps)
        )
        return sorted_eps

    # ------------------------------------------------------------------
    # Sort key
    # ------------------------------------------------------------------

    def _sort_key(
        self, endpoint: EndpointRepresentation
    ) -> tuple[int, str, int, int, str]:
        """
        Build a composite sort key:

        ``(auth_flag, group, method_priority, detail_flag, path)``

        - **auth_flag**: 0 for auth/login endpoints, 1 for everything
          else — ensures authentication runs first.
        - **group**: first tag or the base resource path.
        - **method_priority**: CRUD order from ``_METHOD_PRIORITY``.
        - **detail_flag**: 0 for collection paths (``/pets``),
          1 for detail paths (``/pets/{id}``).  Ensures list-endpoints
          come before detail-endpoints within the same method.
        - **path**: alphabetical tiebreaker.
        """
        is_auth = 0 if self._is_auth_endpoint(endpoint) else 1
        group = self._group_key(endpoint)
        priority = _METHOD_PRIORITY.get(endpoint.method, 99)
        detail = self._detail_flag(endpoint)
        return (is_auth, group, priority, detail, endpoint.path)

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
    # Auth-endpoint detection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_auth_endpoint(endpoint: EndpointRepresentation) -> bool:
        """
        Heuristically determine whether *endpoint* is an authentication /
        login endpoint by checking its path segments, ``operationId``,
        tags, and summary for known auth-related keywords.
        """
        # Collect searchable text fragments (all lowercased)
        fragments: list[str] = []

        # Path segments (split on / and - and _)
        for segment in endpoint.path.lower().strip("/").split("/"):
            fragments.extend(re.split(r"[-_]", segment))

        if endpoint.operation_id:
            # camelCase / snake_case split
            fragments.extend(
                re.split(r"[-_]", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", endpoint.operation_id).lower())
            )

        for tag in endpoint.tags:
            fragments.extend(re.split(r"[-_ ]", tag.lower()))

        if endpoint.summary:
            fragments.extend(endpoint.summary.lower().split())

        return bool(_AUTH_KEYWORDS & set(fragments))

    def is_auth_endpoint(self, endpoint: EndpointRepresentation) -> bool:
        """Public accessor for auth-endpoint detection (used by other services)."""
        return self._is_auth_endpoint(endpoint)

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
