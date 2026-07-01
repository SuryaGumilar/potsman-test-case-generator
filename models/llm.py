"""
Schema that the LLM is expected to return, plus the wrapper used by the
test-case generation pipeline.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class LLMTestOutput(BaseModel):
    """
    Structured output expected from the LLM for a single endpoint.

    These scripts will be injected into the Postman collection item's
    `event` array as pre-request and test scripts.
    """

    pre_request_script: str = Field(
        default="",
        description=(
            "JavaScript code to run *before* the request is sent. "
            "Used for dynamic variable setup, token generation, etc."
        ),
    )
    post_request_script: str = Field(
        default="",
        description=(
            "JavaScript code to run *after* the response is received. "
            "Contains pm.test() assertions for status codes, schemas, etc."
        ),
    )


class GeneratedTestCase(BaseModel):
    """
    Combines the parsed endpoint metadata with LLM-generated test scripts.

    Acts as the hand-off object between the generation pipeline and the
    CollectionBuilder service.
    """

    endpoint_path: str = Field(
        ..., description="Original path template from the spec."
    )
    endpoint_method: str = Field(
        ..., description="HTTP method (lowercase)."
    )
    test_output: LLMTestOutput = Field(
        ..., description="LLM-generated pre/post request scripts."
    )
