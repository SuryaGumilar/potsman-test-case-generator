"""
Request / response models for the /generate-tests endpoint.
"""

from __future__ import annotations

import re

from pydantic import AnyHttpUrl, BaseModel, Field, field_validator

# Matches: https://github.com/<owner>/<repo>/blob/<branch>/<path>
_GITHUB_BLOB_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/blob/(?P<rest>.+)$",
    re.IGNORECASE,
)


def _to_raw_github_url(url: str) -> str:
    """
    If *url* is a GitHub "blob" viewer URL, rewrite it to the equivalent
    raw.githubusercontent.com URL so the spec can be fetched directly.
    """
    m = _GITHUB_BLOB_RE.match(url)
    if m:
        owner = m.group("owner")
        repo = m.group("repo")
        rest = m.group("rest")  # <branch>/<path>
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{rest}"
    return url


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

    @field_validator("url", mode="before")
    @classmethod
    def normalise_github_blob_url(cls, v: object) -> object:
        """Convert a GitHub blob URL to its raw.githubusercontent.com equivalent."""
        if isinstance(v, str):
            return _to_raw_github_url(v)
        return v
