"""
Auth models — resolved representation of an OpenAPI securityScheme.

After the OpenAPIParser resolves the raw spec's ``securitySchemes`` dict
against each endpoint's ``security`` list, the result is a flat list of
``ResolvedAuthScheme`` objects carried by ``EndpointRepresentation`` (and
eventually ``GeneratedTestCase``).  The CollectionBuilder and PromptPreparation
services consume these objects directly — they never need to touch the
raw spec again.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# Auth-type literals that the resolver can produce
AuthType = Literal[
    "bearer",           # HTTP Bearer token
    "basic",            # HTTP Basic (username + password)
    "api_key_header",   # API key sent in a request header
    "api_key_query",    # API key sent as a query-string parameter
    "api_key_cookie",   # API key sent as a Cookie header
    "oauth2",           # OAuth 2 (access token in Authorization: Bearer)
    "openidconnect",    # OpenID Connect (access token in Authorization: Bearer)
]


class ResolvedAuthScheme(BaseModel):
    scheme_name: str = Field(..., description="Key from securitySchemes.")
    auth_type: AuthType = Field(..., description="Normalised auth mechanism.")
    header_name: str | None = Field(
        default=None,
        description="HTTP header name (for header-based schemes).",
    )
    query_param_name: str | None = Field(
        default=None,
        description="Query-string parameter name (for api_key_query).",
    )
    env_var_name: str = Field(
        ...,
        description="Postman environment variable key that holds the credential.",
    )
    postman_value_template: str = Field(
        ...,
        description="Ready-to-use header/param value with {{env_var}} reference.",
    )
    description: str = Field(
        default="",
        description="Human-readable description for the Postman header.",
    )
