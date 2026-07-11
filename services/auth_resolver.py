"""
AuthResolver — resolves OpenAPI ``securitySchemes`` + per-endpoint
``security`` lists into flat ``ResolvedAuthScheme`` objects.

This is the single source of truth for how each auth type is translated
into Postman headers / query params and Postman environment variable names.
Both the ``OpenAPIParser`` (to annotate endpoints) and the
``EnvironmentBuilder`` (to create env-var placeholders) delegate to this
service so variable names are always consistent.
"""

from __future__ import annotations

import logging
from typing import Any

from models.auth import ResolvedAuthScheme

logger = logging.getLogger(__name__)


class AuthResolver:
    """
    Resolves security requirements for a single endpoint.

    Parameters
    ----------
    security_schemes : dict[str, Any]
        The ``components.securitySchemes`` dict from the OpenAPI spec.
        Pass ``{}`` if the spec has no security schemes.
    """

    def __init__(self, security_schemes: dict[str, Any]) -> None:
        self._schemes = security_schemes

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(
        self,
        endpoint_security: list[dict[str, list[str]]],
    ) -> list[ResolvedAuthScheme]:
        """
        Resolve the *endpoint_security* list into typed ``ResolvedAuthScheme``
        objects.

        OpenAPI ``security`` is a list of security-requirement objects.
        Each requirement object maps scheme-name → list of scopes.
        Multiple entries in the outer list are **OR** alternatives.
        Multiple keys inside a single requirement object are **AND**
        (all required simultaneously).

        We collect every scheme across all requirements and deduplicate by
        scheme name so that the user gets every possible auth method.

        Parameters
        ----------
        endpoint_security : list[dict[str, list[str]]]
            The resolved ``security`` field from ``EndpointRepresentation``.

        Returns
        -------
        list[ResolvedAuthScheme]
            One entry per unique auth scheme (deduplicated).
        """
        seen: set[str] = set()
        resolved: list[ResolvedAuthScheme] = []

        for requirement in endpoint_security:
            for scheme_name in requirement:
                if scheme_name in seen:
                    continue
                seen.add(scheme_name)

                scheme_def = self._schemes.get(scheme_name)
                if scheme_def is None:
                    logger.warning(
                        "Security scheme '%s' is referenced by the endpoint "
                        "but not defined in components.securitySchemes — skipping.",
                        scheme_name,
                    )
                    continue

                resolved_scheme = self._resolve_scheme(scheme_name, scheme_def)
                if resolved_scheme is not None:
                    resolved.append(resolved_scheme)

        return resolved

    def env_var_names_for_scheme(
        self, scheme_name: str, scheme_def: dict[str, Any]
    ) -> list[tuple[str, str]]:
        """
        Return ``[(env_var_key, description), ...]`` for the env placeholders
        this scheme needs in the Postman environment.

        Used by ``EnvironmentBuilder`` to create the correct variables.
        """
        resolved = self._resolve_scheme(scheme_name, scheme_def)
        if resolved is None:
            return []

        results: list[tuple[str, str]] = [(resolved.env_var_name, resolved.description)]

        # Basic auth needs two variables: username + password
        if resolved.auth_type == "basic":
            password_var = resolved.env_var_name.replace("_username", "_password")
            results.append((
                password_var,
                f"Password for '{scheme_name}' Basic auth.",
            ))

        return results

    # ------------------------------------------------------------------
    # Scheme resolution
    # ------------------------------------------------------------------

    def _resolve_scheme(
        self, scheme_name: str, scheme_def: dict[str, Any]
    ) -> ResolvedAuthScheme | None:
        """
        Convert a single raw scheme definition into a ``ResolvedAuthScheme``.

        Returns ``None`` for unsupported/unknown scheme types (logged as warning).
        """
        scheme_type: str = scheme_def.get("type", "").lower()

        if scheme_type == "http":
            return self._resolve_http(scheme_name, scheme_def)
        elif scheme_type == "apikey":
            return self._resolve_api_key(scheme_name, scheme_def)
        elif scheme_type == "oauth2":
            return self._resolve_oauth2(scheme_name)
        elif scheme_type == "openidconnect":
            return self._resolve_oidc(scheme_name)
        else:
            logger.warning(
                "Unsupported security scheme type '%s' for '%s' — skipping.",
                scheme_type,
                scheme_name,
            )
            return None

    # ------------------------------------------------------------------
    # Per-type resolvers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_http(
        scheme_name: str, scheme_def: dict[str, Any]
    ) -> ResolvedAuthScheme | None:
        http_scheme = scheme_def.get("scheme", "").lower()

        if http_scheme == "bearer":
            env_var = "bearer_token"
            return ResolvedAuthScheme(
                scheme_name=scheme_name,
                auth_type="bearer",
                header_name="Authorization",
                env_var_name=env_var,
                postman_value_template=f"Bearer {{{{{env_var}}}}}",
                description=f"Bearer token for '{scheme_name}' auth.",
            )

        elif http_scheme == "basic":
            # Basic auth is sent as a single base64-encoded header.
            # We provide a pre-built Postman variable {{basic_credentials}}
            # whose value the user sets to "Base64(username:password)".
            # We also expose separate {{basic_username}} / {{basic_password}}
            # variables in the environment so the user can construct it with
            # the Postman Built-in btoa helper if needed.
            env_var = f"basic_credentials_{scheme_name}"
            return ResolvedAuthScheme(
                scheme_name=scheme_name,
                auth_type="basic",
                header_name="Authorization",
                env_var_name=env_var,
                postman_value_template=f"Basic {{{{{env_var}}}}}",
                description=(
                    f"Basic auth for '{scheme_name}'. "
                    f"Set '{env_var}' to Base64(username:password)."
                ),
            )

        else:
            logger.warning(
                "Unsupported HTTP auth scheme '%s' for '%s' — skipping.",
                http_scheme,
                scheme_name,
            )
            return None

    @staticmethod
    def _resolve_api_key(
        scheme_name: str, scheme_def: dict[str, Any]
    ) -> ResolvedAuthScheme | None:
        location = scheme_def.get("in", "header").lower()
        key_name: str = scheme_def.get("name", scheme_name)
        # Sanitise the key name for use as a variable identifier
        safe_name = key_name.replace("-", "_").replace(" ", "_")
        env_var = f"api_key_{safe_name}"

        if location == "header":
            return ResolvedAuthScheme(
                scheme_name=scheme_name,
                auth_type="api_key_header",
                header_name=key_name,
                env_var_name=env_var,
                postman_value_template=f"{{{{{env_var}}}}}",
                description=f"API key header '{key_name}' for '{scheme_name}'.",
            )
        elif location == "query":
            return ResolvedAuthScheme(
                scheme_name=scheme_name,
                auth_type="api_key_query",
                query_param_name=key_name,
                env_var_name=env_var,
                postman_value_template=f"{{{{{env_var}}}}}",
                description=f"API key query param '{key_name}' for '{scheme_name}'.",
            )
        elif location == "cookie":
            return ResolvedAuthScheme(
                scheme_name=scheme_name,
                auth_type="api_key_cookie",
                header_name="Cookie",
                env_var_name=env_var,
                postman_value_template=f"{key_name}={{{{{env_var}}}}}",
                description=f"API key cookie '{key_name}' for '{scheme_name}'.",
            )
        else:
            logger.warning(
                "Unsupported apiKey location '%s' for '%s' — skipping.",
                location,
                scheme_name,
            )
            return None

    @staticmethod
    def _resolve_oauth2(scheme_name: str) -> ResolvedAuthScheme:
        env_var = "oauth2_access_token"
        return ResolvedAuthScheme(
            scheme_name=scheme_name,
            auth_type="oauth2",
            header_name="Authorization",
            env_var_name=env_var,
            postman_value_template=f"Bearer {{{{{env_var}}}}}",
            description=f"OAuth 2 access token for '{scheme_name}'.",
        )

    @staticmethod
    def _resolve_oidc(scheme_name: str) -> ResolvedAuthScheme:
        env_var = "oidc_access_token"
        return ResolvedAuthScheme(
            scheme_name=scheme_name,
            auth_type="openidconnect",
            header_name="Authorization",
            env_var_name=env_var,
            postman_value_template=f"Bearer {{{{{env_var}}}}}",
            description=f"OpenID Connect access token for '{scheme_name}'.",
        )
