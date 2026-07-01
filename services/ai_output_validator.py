"""
Module 7 — AIOutputValidator

Validates and sanitises the structured output returned by the LLM
before it is injected into the Postman collection.

Validation layers:
1. **Schema conformance** — both fields present and are strings.
2. **Script safety** — no ``require()``, ``eval()``, ``child_process``, etc.
3. **Lightweight syntax** — balanced braces/brackets, no obvious truncation.
4. **Quality heuristic** — post-request script should contain ``pm.test``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from models.llm import LLMTestOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Blocked patterns
# ---------------------------------------------------------------------------

# Most patterns are case-insensitive
_BLOCKED_CI: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        # Node.js / sandbox escape
        r"""\brequire\s*\(\s*['"]""",
        r"""\bchild_process\b""",
        r"""\beval\s*\(""",
        # File-system access
        r"""\bfs\s*\.\s*(?:read|write|unlink|mkdir|rmdir)""",
        # Network exfiltration outside Postman sandbox
        r"""\bfetch\s*\(""",
        r"""\bXMLHttpRequest\b""",
        # Process / OS access
        r"""\bprocess\s*\.\s*(?:env|exit|kill|cwd)""",
        r"""\bos\s*\.\s*(?:exec|system)""",
    )
]

# Case-SENSITIVE patterns — capital-F "Function()" constructor must NOT
# match the lowercase "function" keyword used in normal JS callbacks.
_BLOCKED_CS: list[re.Pattern[str]] = [
    re.compile(r"""\bnew\s+Function\s*\("""),     # new Function(...)
    re.compile(r"""(?<!\bfunction\s)Function\s*\("""),  # standalone Function(...)
]

_BLOCKED_PATTERNS: list[re.Pattern[str]] = _BLOCKED_CI + _BLOCKED_CS


@dataclass
class ValidationResult:
    """Collects warnings and errors during validation."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


class AIOutputValidator:
    """
    Guards against malformed, unsafe, or nonsensical LLM output.

    Call :meth:`validate` to get back a sanitised ``LLMTestOutput`` or
    raise ``ValueError`` if the output is fundamentally broken.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, output: LLMTestOutput) -> LLMTestOutput:
        """
        Validate and return a (possibly sanitised) copy of the output.

        Raises
        ------
        ValueError
            If the output fails a hard validation rule.
        """
        result = ValidationResult()

        # 1. Schema conformance (types guaranteed by Pydantic, but double-check)
        self._check_schema(output, result)

        # 2. Safety scan
        self._check_script_safety(output.pre_request_script, "pre_request_script", result)
        self._check_script_safety(output.post_request_script, "post_request_script", result)

        # 3. Syntax plausibility
        self._check_syntax(output.pre_request_script, "pre_request_script", result)
        self._check_syntax(output.post_request_script, "post_request_script", result)

        # 4. Quality heuristic
        self._check_quality(output, result)

        # Log warnings
        for w in result.warnings:
            logger.warning("AIOutputValidator warning: %s", w)

        # Hard-fail on errors
        if not result.is_valid:
            msg = "; ".join(result.errors)
            logger.error("AIOutputValidator errors: %s", msg)
            raise ValueError(f"LLM output failed validation: {msg}")

        logger.debug("AIOutputValidator: output passed all checks.")
        return output

    # ------------------------------------------------------------------
    # 1. Schema conformance
    # ------------------------------------------------------------------

    @staticmethod
    def _check_schema(output: LLMTestOutput, result: ValidationResult) -> None:
        if not isinstance(output.pre_request_script, str):
            result.errors.append(
                f"'pre_request_script' must be a string, "
                f"got {type(output.pre_request_script).__name__}."
            )
        if not isinstance(output.post_request_script, str):
            result.errors.append(
                f"'post_request_script' must be a string, "
                f"got {type(output.post_request_script).__name__}."
            )

    # ------------------------------------------------------------------
    # 2. Safety
    # ------------------------------------------------------------------

    @staticmethod
    def _check_script_safety(
        script: str, field_name: str, result: ValidationResult
    ) -> None:
        """Scan *script* for blocked patterns."""
        if not script:
            return

        for pattern in _BLOCKED_PATTERNS:
            match = pattern.search(script)
            if match:
                result.errors.append(
                    f"Blocked pattern detected in '{field_name}': "
                    f"'{match.group()}' at position {match.start()}."
                )

    # ------------------------------------------------------------------
    # 3. Lightweight syntax check
    # ------------------------------------------------------------------

    @staticmethod
    def _check_syntax(
        script: str, field_name: str, result: ValidationResult
    ) -> None:
        """
        Quick heuristic for obvious syntax problems:
        - Unbalanced braces ``{ }``
        - Unbalanced brackets ``[ ]``
        - Unbalanced parentheses ``( )``

        This does NOT attempt full JS parsing — it catches the most common
        LLM truncation artefacts.
        """
        if not script:
            return

        pairs = [("{", "}"), ("[", "]"), ("(", ")")]
        for open_ch, close_ch in pairs:
            depth = 0
            for ch in script:
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                if depth < 0:
                    break

            if depth != 0:
                result.warnings.append(
                    f"Unbalanced '{open_ch}{close_ch}' in '{field_name}' "
                    f"(depth delta = {depth}). Script may be truncated."
                )

    # ------------------------------------------------------------------
    # 4. Quality heuristic
    # ------------------------------------------------------------------

    @staticmethod
    def _check_quality(
        output: LLMTestOutput, result: ValidationResult
    ) -> None:
        """
        Soft check: the post-request script should almost always contain
        at least one ``pm.test(`` call.  Missing it suggests the LLM
        hallucinated or misunderstood the task.
        """
        post = output.post_request_script.strip()
        if post and "pm.test(" not in post:
            result.warnings.append(
                "post_request_script does not contain any 'pm.test()' calls. "
                "The LLM may have misunderstood the task."
            )
