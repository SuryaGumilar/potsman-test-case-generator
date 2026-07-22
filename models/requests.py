"""
Request / response models for the /generate-tests endpoint.
"""

from __future__ import annotations

from pydantic import AnyHttpUrl, BaseModel, Field


class OpenAPIUploadResponse(BaseModel):
    """Response returned after successfully generating a Postman collection."""

    message: str = Field(
        ...,
        description="Human-readable status message.",
        examples=["Postman collection generated successfully."],
    )
    collection_name: str = Field(
        ...,
        description="Name of the generated Postman collection.",
    )
    total_endpoints: int = Field(
        ...,
        ge=0,
        description="Number of endpoints processed from the OpenAPI spec.",
    )
    download_url: str = Field(
        ...,
        description="Relative URL to download the generated collection JSON.",
    )


class GenerateFromUrlRequest(BaseModel):
    """Request body for the ``POST /generate-tests/from-url`` endpoint."""

    url: AnyHttpUrl = Field(
        ...,
        description=(
            "Publicly accessible URL of an OpenAPI 3.x specification file. "
            "Supported formats: JSON, YAML, or YML. "
            "Must use the http or https scheme."
        ),
        examples=["https://petstore3.swagger.io/api/v3/openapi.json"],
    )
