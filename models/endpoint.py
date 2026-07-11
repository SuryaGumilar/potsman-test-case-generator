"""
Internal representation of an OpenAPI endpoint, fully decoupled from the
raw spec so downstream services work with a clean, typed data structure.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from models.auth import ResolvedAuthScheme


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class HttpMethod(str, Enum):
    """Standard HTTP methods supported by OpenAPI 3.x."""

    GET = "get"
    POST = "post"
    PUT = "put"
    PATCH = "patch"
    DELETE = "delete"
    HEAD = "head"
    OPTIONS = "options"
    TRACE = "trace"


class ParameterLocation(str, Enum):
    """Where a parameter appears in the HTTP request (OpenAPI `in` field)."""

    QUERY = "query"
    HEADER = "header"
    PATH = "path"
    COOKIE = "cookie"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class EndpointParameter(BaseModel):
    """A single query-param, header, path-param, or cookie extracted from the spec."""

    name: str = Field(..., description="Parameter name as declared in the spec.")
    location: ParameterLocation = Field(
        ...,
        description="Where the parameter appears (query, header, path, cookie).",
    )
    required: bool = Field(
        default=False,
        description="Whether the parameter is mandatory.",
    )
    schema_type: str | None = Field(
        default=None,
        description="JSON-Schema type hint (e.g. 'string', 'integer').",
    )
    description: str | None = Field(
        default=None,
        description="Human-readable description from the spec.",
    )
    example: Any = Field(
        default=None,
        description="Example value, if provided in the spec.",
    )


class SchemaObject(BaseModel):
    """
    A lightweight wrapper around an arbitrary JSON-Schema object.

    Rather than trying to model the full JSON-Schema spec in Pydantic,
    we store the raw dict and expose convenience fields.
    """

    raw: dict[str, Any] = Field(
        default_factory=dict,
        description="The raw JSON-Schema dict straight from the spec.",
    )
    content_type: str = Field(
        default="application/json",
        description="Media type this schema describes.",
    )


# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------

class EndpointRepresentation(BaseModel):
    """
    Fully-resolved internal representation of a single API endpoint.

    One instance per (path + method) combination in the OpenAPI spec.
    """

    path: str = Field(
        ...,
        description="URL path template, e.g. '/users/{user_id}'.",
        examples=["/users/{user_id}", "/pets"],
    )
    method: HttpMethod = Field(
        ...,
        description="HTTP method for this endpoint.",
    )
    operation_id: str | None = Field(
        default=None,
        description="The operationId from the spec, if present.",
    )
    summary: str | None = Field(
        default=None,
        description="Short summary from the spec.",
    )
    description: str | None = Field(
        default=None,
        description="Longer description from the spec.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Tags associated with this operation.",
    )
    parameters: list[EndpointParameter] = Field(
        default_factory=list,
        description="All parameters (query, header, path, cookie).",
    )
    request_body: SchemaObject | None = Field(
        default=None,
        description="Request body schema, if applicable.",
    )
    responses: dict[str, SchemaObject] = Field(
        default_factory=dict,
        description="Mapping of HTTP status code → response schema.",
    )
    security: list[dict[str, list[str]]] = Field(
        default_factory=list,
        description="Security requirements for this endpoint.",
    )
    auth_schemes: list[ResolvedAuthScheme] = Field(
        default_factory=list,
        description=(
            "Fully-resolved auth schemes for this endpoint, derived from "
            "the security field and components.securitySchemes. "
            "Ready to inject into Postman requests."
        ),
    )
