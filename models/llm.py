"""
Schema that the LLM is expected to return, plus the wrapper used by the
test-case generation pipeline.

New shape (v3):
  The LLM now returns ONE structured object per endpoint containing:
  - positive_test   : the happy-path payload + pre/post scripts.
  - negative_tests_array : a list of bad-input payloads designed with
                           Equivalence Partitioning and Boundary Value
                           Analysis (no separate scripts required).

  Each negative scenario now uses explicit ``path_params`` and
  ``query_params`` sub-keys instead of a flat ``parameters`` dict,
  so the CollectionBuilder can inject them into the correct location
  without runtime URL-sniffing.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from models.auth import ResolvedAuthScheme


# ---------------------------------------------------------------------------
# Positive test
# ---------------------------------------------------------------------------

class PositiveTest(BaseModel):
    """
    The happy-path (valid-input) test case for a single endpoint.

    Carries both the request payload and the Postman scripts that
    assert the expected success response.
    """

    payload: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "A concrete, valid JSON request body for the endpoint. "
            "For endpoints without a body (GET, DELETE, etc.) this is empty."
        ),
    )
    pre_request_script: str = Field(
        default="",
        description=(
            "JavaScript executed BEFORE the request is sent. "
            "Used for dynamic variable setup, token generation, etc."
        ),
    )
    post_request_script: str = Field(
        default="",
        description=(
            "JavaScript executed AFTER the response is received. "
            "Must contain pm.test() assertions for the success scenario."
        ),
    )


# ---------------------------------------------------------------------------
# Negative test scenario
# ---------------------------------------------------------------------------

class NegativeTestScenario(BaseModel):
    """
    A single negative-input test scenario.

    ``path_params`` and ``query_params`` are kept separate so the
    CollectionBuilder can inject them into the right part of the request
    without needing to inspect the URL template at runtime.
    """

    technique: str = Field(
        ...,
        description="Testing technique used: 'EP' (Equivalence Partitioning) or 'BVA' (Boundary Value Analysis).",
    )
    payload: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The bad-input request body dict, or null for endpoints with no "
            "body or when only parameters are mutated."
        ),
    )
    path_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Invalid path parameter overrides for this scenario. "
            "Keys must be parameter names that appear as {name} in the URL path "
            "(e.g. {\"user_id\": \"abc\", \"order_id\": -1}). "
            "Omit or set to null when the scenario does not mutate path parameters."
        ),
    )
    query_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Invalid query parameter overrides for this scenario. "
            "Keys are query parameter names "
            "(e.g. {\"page\": -1, \"limit\": \"abc\"}). "
            "Omit or set to null when the scenario does not mutate query parameters."
        ),
    )
    expected_status: int = Field(
        ...,
        description="The HTTP status code the API should return for this bad input (e.g. 400, 422, 404).",
    )


# ---------------------------------------------------------------------------
# LLM output root
# ---------------------------------------------------------------------------

class LLMTestOutput(BaseModel):
    """
    Root structured output expected from the LLM for a single endpoint.

    Contains exactly:
    - ``positive_test``        — one happy-path test with scripts.
    - ``negative_tests_array`` — N bad-input payloads (EP + BVA driven).
    """

    positive_test: PositiveTest = Field(
        ...,
        description="The valid happy-path test case.",
    )
    negative_tests_array: list[NegativeTestScenario] = Field(
        default_factory=list,
        description=(
            "An array of negative-test scenario objects, each targeting one "
            "bad-input case. Use 'path_params' for URL path variable overrides "
            "and 'query_params' for query string overrides — never mix them "
            "into a single flat dict. At least one of 'payload', 'path_params', "
            "or 'query_params' must be non-null per scenario."
        ),
    )


# ---------------------------------------------------------------------------
# Pipeline hand-off model
# ---------------------------------------------------------------------------

class GeneratedTestCase(BaseModel):
    """
    Combines the parsed endpoint metadata with LLM-generated test data.

    Acts as the hand-off object between the generation pipeline and
    the CollectionBuilder service.
    """

    endpoint_path: str = Field(
        ..., description="Original path template from the spec."
    )
    endpoint_method: str = Field(
        ..., description="HTTP method (lowercase)."
    )
    test_output: LLMTestOutput = Field(
        ..., description="LLM-generated positive + negative test data."
    )
    auth_schemes: list[ResolvedAuthScheme] = Field(
        default_factory=list,
        description=(
            "Fully-resolved auth schemes for this endpoint. "
            "The CollectionBuilder injects the appropriate headers/query-params "
            "based on these entries."
        ),
    )
