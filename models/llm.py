"""
Schema that the LLM is expected to return, plus the wrapper used by the
test-case generation pipeline.

New shape (v2):
  The LLM now returns ONE structured object per endpoint containing:
  - positive_test   : the happy-path payload + pre/post scripts.
  - negative_tests_array : a list of bad-input payloads designed with
                           Equivalence Partitioning and Boundary Value
                           Analysis (no separate scripts required).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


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
    negative_tests_array: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "An array of negative-test payload objects. Each entry is a "
            "self-contained dict describing one bad-input scenario, with "
            "keys: 'description' (str), 'technique' ('EP' | 'BVA'), "
            "and 'payload' (dict | null)."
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
