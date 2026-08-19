"""
Assembles a complete Postman Collection v2.1.0 JSON from the generated
test cases and environment data.

Spec reference:
https://schema.getpostman.com/json/collection/v2.1.0/collection.json
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from models.auth import ResolvedAuthScheme
from models.endpoint import EndpointParameter, ParameterLocation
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

    # Public API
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
            # _build_items returns [positive_item, *negative_items]
            items = self._build_items(tc, base_url)
            folder_name = self._folder_name(tc)
            if folder_name:
                folders.setdefault(folder_name, []).extend(items)
            else:
                ungrouped.extend(items)

        # Assemble top-level item list (folders first, then ungrouped).
        # Preserve insertion order — the EndpointSorter has already arranged
        # test_cases in the correct execution sequence (auth-first → CRUD order).
        # Re-sorting alphabetically here would discard that intentional ordering.
        top_items: list[dict[str, Any]] = []
        for fname, fitems in folders.items():
            top_items.append({
                "name": fname,
                "item": fitems,
            })
        top_items.extend(ungrouped)

        collection: dict[str, Any] = {
            "info": self._create_info_block(collection_name),
            "item": top_items,
        }

        total_items = sum(
            len(f["item"]) for f in top_items if "item" in f
        ) + len(ungrouped)
        logger.info(
            "Built Postman Collection '%s' with %d total items in %d folders.",
            collection_name,
            total_items,
            len(folders),
        )
        return collection

    # Info block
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

    # Item assembly
    def _build_items(
        self, test_case: GeneratedTestCase, base_url: str
    ) -> list[dict[str, Any]]:
        """
        Convert one ``GeneratedTestCase`` into exactly **two** Postman items:

        1. ``[Endpoint Name] - Positive``
           The happy-path request with the LLM-generated pre/post scripts
           and the valid payload pre-populated in the body.

        2. ``[Endpoint Name] - Negative Looping``
           A single request that iterates through the entire
           ``negative_tests_array`` via ``postman.setNextRequest`` so that
           the Collection Runner runs every bad-input scenario without
           requiring a separate Postman item per case.
        """
        method = _METHOD_MAP.get(
            test_case.endpoint_method.lower(), test_case.endpoint_method.upper()
        )
        path = test_case.endpoint_path
        pt = test_case.test_output.positive_test
        neg_array = test_case.test_output.negative_tests_array

        # All resolved auth schemes for this endpoint (may be empty)
        auth_schemes = test_case.auth_schemes

        # Human-readable base name used in both item names
        endpoint_label = f"{method} {path}"

        # ── 1. Positive item ───────────────────────────────────────────
        positive_item = self._build_positive_item(
            method=method,
            path=path,
            base_url=base_url,
            label=endpoint_label,
            pt=pt,
            auth_schemes=auth_schemes,
            endpoint_parameters=test_case.endpoint_parameters,
        )

        # ── 2. Negative Looping item ───────────────────────────────────
        negative_item = self._build_negative_looping_item(
            method=method,
            path=path,
            base_url=base_url,
            label=endpoint_label,
            neg_array=neg_array,
            auth_schemes=auth_schemes,
            endpoint_parameters=test_case.endpoint_parameters,
        )

        return [positive_item, negative_item]

    # Keep the old name as a thin wrapper for backward-compat
    def _build_item(
        self, test_case: GeneratedTestCase, base_url: str
    ) -> dict[str, Any]:
        """Return only the positive item (used by legacy callers)."""
        return self._build_items(test_case, base_url)[0]

    def _build_positive_item(
        self,
        method: str,
        path: str,
        base_url: str,
        label: str,
        pt: Any,
        auth_schemes: list[ResolvedAuthScheme] | None = None,
        endpoint_parameters: list[EndpointParameter] | None = None,
    ) -> dict[str, Any]:
        """Build the happy-path Postman item.

        Query-param fallback
        --------------------
        The LLM's ``pre_request_script`` is expected to call
        ``pm.variables.set("name", value)`` for every query param, but may
        omit some.  We prepend a generated seed script that pre-populates all
        query params from the spec's ``example`` / ``schema_type`` defaults.
        The LLM's script runs immediately after and overrides any value it
        explicitly sets, so LLM values always take precedence.
        """
        query_params = [
            p for p in (endpoint_parameters or [])
            if p.location == ParameterLocation.QUERY
        ]
        request = self._build_request(
            method, path, base_url, body_override=pt.payload,
            auth_schemes=auth_schemes or [],
            query_params=query_params,
        )
        item: dict[str, Any] = {
            "name": f"{label} - Positive",
            "request": request,
            "response": [],
        }

        events: list[dict[str, Any]] = []

        # Build the fallback seed script when there are query params.
        # It sets every param to a safe default so the URL is valid even if
        # the LLM's script omits some. The LLM script runs after and wins.
        if query_params:
            fallback_map = self._build_param_fallback_map(query_params)
            if fallback_map:
                seed_lines = [
                    "// Seed query-param defaults — overridden by the script below if set explicitly.",
                ]
                for name, val in fallback_map.items():
                    js_val = json.dumps(str(val))
                    seed_lines.append(
                        f"if (pm.variables.get({json.dumps(name)}) === undefined || "
                        f"pm.variables.get({json.dumps(name)}) === null || "
                        f"pm.variables.get({json.dumps(name)}) === \"\") {{"
                    )
                    seed_lines.append(f"    pm.variables.set({json.dumps(name)}, {js_val});")
                    seed_lines.append("}")
                seed_script = "\n".join(seed_lines)

                if pt.pre_request_script:
                    # Prepend seed, then run LLM script
                    combined = seed_script + "\n\n" + pt.pre_request_script
                    events.append(self._build_event("prerequest", combined))
                else:
                    events.append(self._build_event("prerequest", seed_script))
        elif pt.pre_request_script:
            events.append(self._build_event("prerequest", pt.pre_request_script))

        if pt.post_request_script:
            events.append(self._build_event("test", pt.post_request_script))
        if events:
            item["event"] = events
        return item

    def _build_negative_looping_item(
        self,
        method: str,
        path: str,
        base_url: str,
        label: str,
        neg_array: list[dict[str, Any]],
        auth_schemes: list[ResolvedAuthScheme] | None = None,
        endpoint_parameters: list[EndpointParameter] | None = None,
    ) -> dict[str, Any]:
        """
        Build the single looping Postman item that cycles through every
        entry in *neg_array* using ``postman.setNextRequest``.

        Body
        ----
        Uses the Postman variable ``{{current_negative_payload}}`` so
        that the pre-request script can swap in a different JSON payload
        on every iteration without touching the request definition.

        Query parameters
        ----------------
        All known query params are pre-registered in ``url.query`` with
        ``{{_neg_qp_<name>}}`` placeholder values.  The pre-request script
        writes the desired invalid value (or the valid fallback) via
        ``pm.variables.set``, so Postman resolves them at send-time.
        Using pm.variables instead of mutating pm.request.url is the only
        reliable approach in the Postman pre-request sandbox.

        Loop variable key
        -----------------
        A per-endpoint scoped key (``_neg_queue_<METHOD>_<slug>``) is
        used so that multiple endpoints running in the same Collection
        Runner session do not clobber each other's queues.
        """
        # Derive a safe JS identifier for the queue variable
        slug = re.sub(r"[^a-zA-Z0-9]", "_", path.strip("/"))
        queue_key = f"_neg_queue_{method}_{slug}"
        item_name = f"{label} - Negative Looping"

        all_params = endpoint_parameters or []

        # Collect known query/path param names for placeholder registration
        known_query_params: list[str] = [
            p.name for p in all_params if p.location == ParameterLocation.QUERY
        ]
        known_path_params: list[str] = [
            p.name for p in all_params if p.location == ParameterLocation.PATH
        ]

        # Build fallback value maps from the spec (example → schema_type default)
        # These are used when the LLM omits a param value in a scenario.
        fallback_query = self._build_param_fallback_map(
            [p for p in all_params if p.location == ParameterLocation.QUERY]
        )
        fallback_path = self._build_param_fallback_map(
            [p for p in all_params if p.location == ParameterLocation.PATH]
        )

        # Serialise the full array as a JSON literal for embedding.
        # neg_array contains NegativeTestScenario Pydantic models, so we must
        # convert them to plain dicts first; exclude_none keeps the payload lean.
        neg_array_serialisable = [
            s.model_dump(exclude_none=True) for s in neg_array
        ]
        neg_array_json = json.dumps(neg_array_serialisable, indent=None, ensure_ascii=False)

        # Pre-request script
        # On the FIRST run the queue variable does not exist, so we
        # initialise it from the embedded literal. On subsequent runs
        # (looped back by setNextRequest) the variable already holds the
        # remaining items.
        #
        # Fallback strategy for untouched params:
        #   If the LLM only specifies the one param being tested (and omits
        #   the rest), we fall back to the spec-provided example values so
        #   the request stays valid everywhere except the targeted param.
        pre_script = f"""\
        var QUEUE_KEY = "{queue_key}";
        var KNOWN_QUERY_PARAMS = {json.dumps(known_query_params)};
        var KNOWN_PATH_PARAMS = {json.dumps(known_path_params)};
        var FALLBACK_QUERY_PARAMS = {json.dumps(fallback_query)};
        var FALLBACK_PATH_PARAMS = {json.dumps(fallback_path)};

        // Initialise the queue on the first execution
        var queueRaw = pm.variables.get(QUEUE_KEY);
        var queue;
        if (!queueRaw) {{
            // Embed the full negative_tests_array produced by the AI
            var negativeTestsArray = {neg_array_json};
            queue = negativeTestsArray;
        }} else {{
            queue = JSON.parse(queueRaw);
        }}

        // Pop the next scenario
        var scenario = queue.shift();

        // Expose the payload so the request body template can resolve it
        pm.variables.set("current_negative_payload",
            scenario && scenario.payload !== null && scenario.payload !== undefined
                ? JSON.stringify(scenario.payload)
                : "{{}}");

        // Store the expected status for the test script to read
        pm.variables.set("_neg_expected_status",
            scenario ? String(scenario.expected_status || 400) : "400");

        // Store the scenario description for logging
        pm.variables.set("_neg_description",
            scenario ? (scenario.description || "") : "");

        // Apply path parameter values.
        // Use the LLM-provided value when present; fall back to the spec
        // example so the URL stays resolvable even for untouched params.
        var injectedParamKeys = [];
        KNOWN_PATH_PARAMS.forEach(function(name) {{
            var scenarioVal =
                scenario && scenario.path_params && scenario.path_params[name] !== undefined
                    ? String(scenario.path_params[name])
                    : null;
            if (scenarioVal !== null) {{
                pm.variables.set(name, scenarioVal);
                injectedParamKeys.push("path:" + name);
            }} else if (FALLBACK_PATH_PARAMS[name] !== undefined) {{
                // LLM omitted this path param — use spec fallback so URL resolves
                pm.variables.set(name, String(FALLBACK_PATH_PARAMS[name]));
                // Not pushed to injectedParamKeys so it won't be unset after the request
            }}
        }});

        // Apply query parameter values.
        // Use the LLM-provided value when present; fall back to the spec
        // example so the other params remain valid and don't break the request.
        KNOWN_QUERY_PARAMS.forEach(function(name) {{
            var scenarioVal =
                scenario && scenario.query_params && scenario.query_params[name] !== undefined
                    ? String(scenario.query_params[name])
                    : null;
            if (scenarioVal !== null) {{
                pm.variables.set("_neg_qp_" + name, scenarioVal);
                injectedParamKeys.push("query:" + name);
            }} else if (FALLBACK_QUERY_PARAMS[name] !== undefined) {{
                // LLM omitted this query param — use spec fallback to keep request valid
                pm.variables.set("_neg_qp_" + name, String(FALLBACK_QUERY_PARAMS[name]));
            }} else {{
                // No fallback available — clear the placeholder
                pm.variables.unset("_neg_qp_" + name);
            }}
        }});

        // Handle query params that the LLM returned but are NOT in the known
        // list (e.g. the LLM invented a new param name).  Log a warning only.
        if (scenario && scenario.query_params) {{
            Object.keys(scenario.query_params).forEach(function(key) {{
                if (KNOWN_QUERY_PARAMS.indexOf(key) === -1) {{
                    console.warn("[neg-loop] Unknown query param '" + key + "' — ignored (not in endpoint spec).");
                }}
            }});
        }}

        pm.variables.set("_neg_injected_param_keys", JSON.stringify(injectedParamKeys));

        // Save the remaining queue
        pm.variables.set(QUEUE_KEY, JSON.stringify(queue));"""

        # Post-request script
        # 1. Assert the response is an error (>= 400).
        # 2. If items remain in the queue, loop back to this request.
        # 3. Once empty, clean up all temporary variables.
        post_script = f"""\
        var QUEUE_KEY = "{queue_key}";
        var KNOWN_QUERY_PARAMS = {json.dumps(known_query_params)};
        var expectedStatus = parseInt(pm.variables.get("_neg_expected_status") || "400", 10);
        var description = pm.variables.get("_neg_description") || "Negative scenario";

        pm.test(description + " — status is " + expectedStatus, function () {{
            pm.response.to.have.status(expectedStatus);
        }});

        // Clean up path-param and query-param local variables set by the
        // pre-request script so invalid values never bleed into the next request.
        var injectedKeysRaw = pm.variables.get("_neg_injected_param_keys");
        var injectedKeys = injectedKeysRaw ? JSON.parse(injectedKeysRaw) : [];
        injectedKeys.forEach(function(tagged) {{
            if (tagged.indexOf("path:") === 0) {{
                pm.variables.unset(tagged.slice(5)); // remove "path:" prefix
            }}
            // query vars are cleared at the top of each pre-request iteration;
            // no explicit unset needed here.
        }});

        // Check remaining queue
        var remainingRaw = pm.variables.get(QUEUE_KEY);
        var remaining = remainingRaw ? JSON.parse(remainingRaw) : [];

        if (remaining.length > 0) {{
            // More scenarios to run — loop back to this request
            pm.execution.setNextRequest(pm.info.requestName);
        }} else {{
            // All scenarios exhausted — clean up all temporary variables
            pm.variables.unset(QUEUE_KEY);
            pm.variables.unset("current_negative_payload");
            pm.variables.unset("_neg_expected_status");
            pm.variables.unset("_neg_description");
            pm.variables.unset("_neg_injected_param_keys");
            // Clean up any leftover query-param placeholder variables
            KNOWN_QUERY_PARAMS.forEach(function(name) {{
                pm.variables.unset("_neg_qp_" + name);
            }});
        }}"""

        # Request: body uses the {{current_negative_payload}} variable.
        # Query params are pre-registered as {{_neg_qp_<name>}} placeholders.
        request = self._build_request(
            method, path, base_url, body_override=None,
            auth_schemes=auth_schemes or [],
            query_params=[
                p for p in (endpoint_parameters or [])
                if p.location == ParameterLocation.QUERY
            ],
            query_var_prefix="_neg_qp_",
        )
        # Override the raw body with the Postman variable template
        if method in ("POST", "PUT", "PATCH") or neg_array:
            request["header"] = [h for h in request.get("header", [])
                                  if h["key"] != "Content-Type"]
            request["header"].append({
                "key": "Content-Type",
                "value": "application/json",
            })
            request["body"] = {
                "mode": "raw",
                "raw": "{{current_negative_payload}}",
                "options": {"raw": {"language": "json"}},
            }

        return {
            "name": item_name,
            "request": request,
            "response": [],
            "event": [
                self._build_event("prerequest", pre_script),
                self._build_event("test", post_script),
            ],
        }

    # Request object
    @staticmethod
    def _build_param_fallback_map(
        params: list[EndpointParameter],
    ) -> dict[str, Any]:
        """
        Build a ``{name: value}`` dict of safe fallback values for a list
        of parameters, used as a code-level safety net when the LLM fails
        to include a param value in a negative scenario.

        Priority: spec ``example`` field → type-based default
        (1 for integer/number, "test" for string, True for boolean).
        """
        _TYPE_DEFAULTS: dict[str, Any] = {
            "integer": 1,
            "number": 1.0,
            "boolean": True,
            "string": "test",
        }
        result: dict[str, Any] = {}
        for p in params:
            if p.example is not None:
                result[p.name] = p.example
            elif p.schema_type and p.schema_type in _TYPE_DEFAULTS:
                result[p.name] = _TYPE_DEFAULTS[p.schema_type]
            else:
                result[p.name] = "1"  # safe universal fallback
        return result

    # Request object
    def _build_request(
        self,
        method: str,
        path: str,
        base_url: str,
        body_override: dict[str, Any] | list[Any] | None = None,
        auth_schemes: list[ResolvedAuthScheme] | None = None,
        query_params: list[EndpointParameter] | None = None,
        query_var_prefix: str = "",
    ) -> dict[str, Any]:
        """
        Build a Postman ``request`` object with method, URL, headers, and body.

        Parameters
        ----------
        body_override : dict | None
            When provided, serialise this dict as the raw body instead of
            the empty placeholder.  Pass ``None`` for no-body endpoints.
        auth_schemes : list[ResolvedAuthScheme] | None
            All resolved auth schemes for this endpoint.  For each scheme:
            - Header-based (bearer, basic, api_key_header, api_key_cookie,
              oauth2, openidconnect) → injected as a Postman header.
            - Query-param-based (api_key_query) → appended to ``url.query``.
            Multiple schemes are all injected (AND semantics — the request
            carries every credential the server may check).
        query_params : list[EndpointParameter] | None
            Query parameters declared in the endpoint spec.  Each is added
            to ``url.query`` as a ``{{<query_var_prefix><name>}}`` Postman
            variable placeholder so that pre-request scripts can inject
            values via ``pm.variables.set()`` and they actually appear in
            the URL sent by Postman.
        query_var_prefix : str
            Variable-name prefix to use for the placeholders.  Empty string
            (default) means ``{{name}}`` — used for the positive test so that
            the LLM-generated ``pm.variables.set("name", ...)`` resolves
            correctly.  Pass ``"_neg_qp_"`` for negative tests to avoid
            collisions with path-param variables of the same name.
        """
        schemes: list[ResolvedAuthScheme] = auth_schemes or []

        # Break path into segments, converting {var} or :var → {{var}}
        raw_segments = [s for s in path.strip("/").split("/") if s]
        url_segments: list[str] = []
        path_variables: list[dict[str, str]] = []

        for seg in raw_segments:
            match = _PATH_VAR_RE.fullmatch(seg)
            if match:
                var_name = match.group(1)
                url_segments.append(f"{{{{{var_name}}}}}")
                path_variables.append({
                    "key": var_name,
                    "value": "",
                    "description": f"Path variable '{var_name}'",
                })
            elif seg.startswith(":"):
                var_name = seg[1:]
                url_segments.append(f"{{{{{var_name}}}}}")
                path_variables.append({
                    "key": var_name,
                    "value": "",
                    "description": f"Path variable '{var_name}'",
                })
            else:
                url_segments.append(seg)

        postman_path = _PATH_VAR_RE.sub(r"{{\1}}", path)
        postman_path = re.sub(r":(\w+)", r"{{\1}}", postman_path)

        # Separate header-based vs query-param-based auth
        auth_headers, auth_query_params = self._split_auth_schemes(schemes)

        # Build the full query list: auth query params first, then endpoint
        # query params registered as {{<prefix><name>}} variable placeholders.
        all_query_params: list[dict[str, str]] = list(auth_query_params)
        for qp in (query_params or []):
            placeholder = f"{{{{{query_var_prefix}{qp.name}}}}}"
            entry: dict[str, str] = {
                "key": qp.name,
                "value": placeholder,
            }
            if qp.description:
                entry["description"] = qp.description
            all_query_params.append(entry)

        url_obj: dict[str, Any] = {
            "raw": f"{base_url}{postman_path}",
            "host": [base_url],
            "path": url_segments,
        }
        if path_variables:
            url_obj["variable"] = path_variables
        if all_query_params:
            url_obj["query"] = all_query_params

        request: dict[str, Any] = {
            "method": method,
            "header": list(auth_headers),   # start with auth headers
            "url": url_obj,
        }

        # Add body for methods that carry one
        if method in ("POST", "PUT", "PATCH") or body_override:
            request["header"].append({
                "key": "Content-Type",
                "value": "application/json",
            })
            raw_body = (
                json.dumps(body_override, indent=2, ensure_ascii=False)
                if body_override
                else ""
            )
            request["body"] = {
                "mode": "raw",
                "raw": raw_body,
                "options": {"raw": {"language": "json"}},
            }

        return request

    @staticmethod
    def _split_auth_schemes(
        schemes: list[ResolvedAuthScheme],
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """
        Partition resolved auth schemes into header entries and query-param
        entries for the Postman URL object.

        Returns
        -------
        (headers, query_params)
            Both are lists of Postman key/value dicts ready to embed in the
            request object.
        """
        headers: list[dict[str, str]] = []
        query_params: list[dict[str, str]] = []

        for scheme in schemes:
            if scheme.auth_type == "api_key_query":
                query_params.append({
                    "key": scheme.query_param_name or scheme.env_var_name,
                    "value": scheme.postman_value_template,
                    "description": scheme.description,
                })
            else:
                # All other types inject a header
                if scheme.header_name:
                    headers.append({
                        "key": scheme.header_name,
                        "value": scheme.postman_value_template,
                        "description": scheme.description,
                    })

        return headers, query_params

    # Event (script) objects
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

    # Helpers
    @staticmethod
    def _resolve_base_url(environment: dict[str, Any] | None) -> str:
        """
        Always return the Postman variable placeholder ``{{base_url}}``
        so that every request in the collection references the
        environment variable rather than hard-coding the server URL.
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
