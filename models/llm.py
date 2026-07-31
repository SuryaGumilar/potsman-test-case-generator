"""
Schema that the LLM is expected to return, plus the wrapper used by the
test-case generation pipeline.

The LLM returns ONE structured object per endpoint containing:
positive_test and negative_tests_array
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from models.auth import ResolvedAuthScheme
from models.endpoint import EndpointParameter


# Positive test
class PositiveTest(BaseModel):
    payload: dict[str, Any] | list[Any] = Field(
        default_factory=dict,
        description=(
            "A concrete, valid JSON request body for the endpoint. "
            "May be a JSON object (dict) or a JSON array (list) depending on "
            "the endpoint's request body schema. "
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


# Negative test scenario
class NegativeTestScenario(BaseModel):
    """
    A single negative-input test scenario.

    ``path_params`` and ``query_params`` are kept separate so the
    CollectionBuilder can inject them into the right part of the request.
    """

    description: str = Field(
        ...,
        description="One sentence explaining what makes this input invalid.",
    )
    payload: dict[str, Any] | list[Any] | None = Field(
        default=None,
        description=(
            "The bad-input request body (object or array), or null for "
            "endpoints with no body or when only parameters are mutated."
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


# LLM output root
class LLMTestOutput(BaseModel):
    """
    Root structured output expected from the LLM for a single endpoint.
    """

    positive_test: PositiveTest = Field(
        ...,
        description="The valid happy-path test case.",
    )
    negative_tests_array: list[NegativeTestScenario] = Field(
        default_factory=list,
        description=(
            "An array of negative-test scenario objects. Each entry describes "
            "one bad-input case with a human-readable 'description', an optional "
            "'payload' for request-body mutation, optional 'path_params' and "
            "'query_params' for parameter overrides, and the 'expected_status' "
            "HTTP code the API should return."
        ),
    )


# Pipeline hand-off model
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
    endpoint_parameters: list[EndpointParameter] = Field(
        default_factory=list,
        description=(
            "All parameters (query, path, header, cookie) declared for this endpoint. "
            "Used by CollectionBuilder to inject query-param placeholders into the "
            "Postman URL so pm.variables.set() calls in scripts actually take effect."
        ),
    )
