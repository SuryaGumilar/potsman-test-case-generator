"""
Module 7 — AIOutputValidator

Validates and sanitises the structured output returned by the LLM
before it is injected into the Postman collection.

Validation layers (updated for v3 schema):
1. **Schema conformance** — positive_test fields present and correct types;
   negative_tests_array is a non-empty list of valid NegativeTestScenario objects.
2. **Script safety** — no ``require()``, ``eval()``, ``child_process``, etc.
3. **Lightweight syntax** — balanced braces/brackets, no obvious truncation.
4. **Quality heuristic** — positive post_request_script has ``pm.test``;
   each negative entry has a recognised technique tag (EP | BVA).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from models.llm import LLMTestOutput, NegativeTestScenario, PositiveTest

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
    re.compile(r"""\bnew\s+Function\s*\("""),
    re.compile(r"""(?<!\bfunction\s)Function\s*\("""),
]

_BLOCKED_PATTERNS: list[re.Pattern[str]] = _BLOCKED_CI + _BLOCKED_CS

_VALID_TECHNIQUES = {"EP", "BVA"}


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

        # 1. Schema conformance
        self._check_schema(output, result)

        # 2. Safety scan on the JS scripts inside positive_test
        pt = output.positive_test
        self._check_script_safety(pt.pre_request_script, "positive_test.pre_request_script", result)
        self._check_script_safety(pt.post_request_script, "positive_test.post_request_script", result)

        # 3. Syntax plausibility
        self._check_syntax(pt.pre_request_script, "positive_test.pre_request_script", result)
        self._check_syntax(pt.post_request_script, "positive_test.post_request_script", result)

        # 4. Quality heuristics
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
        """Verify the positive_test fields and negative_tests_array structure."""
        pt = output.positive_test

        if not isinstance(pt.pre_request_script, str):
            result.errors.append(
                f"'positive_test.pre_request_script' must be a string, "
                f"got {type(pt.pre_request_script).__name__}."
            )
        if not isinstance(pt.post_request_script, str):
            result.errors.append(
                f"'positive_test.post_request_script' must be a string, "
                f"got {type(pt.post_request_script).__name__}."
            )
        if not isinstance(pt.payload, dict):
            result.errors.append(
                f"'positive_test.payload' must be a dict, "
                f"got {type(pt.payload).__name__}."
            )

        if not isinstance(output.negative_tests_array, list):
            result.errors.append(
                f"'negative_tests_array' must be a list, "
                f"got {type(output.negative_tests_array).__name__}."
            )
            return  # Can't iterate further

        for i, entry in enumerate(output.negative_tests_array):
            if not isinstance(entry, NegativeTestScenario):
                result.errors.append(
                    f"negative_tests_array[{i}] must be a NegativeTestScenario, "
                    f"got {type(entry).__name__}."
                )
                continue

            # description, payload, and expected_status are required fields on the model;
            # Pydantic already enforces their presence at parse time, but we
            # do a belt-and-braces check here for extra safety.
            for required_attr in ("description", "payload", "expected_status"):
                if not hasattr(entry, required_attr):
                    result.errors.append(
                        f"negative_tests_array[{i}] missing required attribute "
                        f"'{required_attr}'."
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
    # 4. Quality heuristics
    # ------------------------------------------------------------------

    @staticmethod
    def _check_quality(
        output: LLMTestOutput, result: ValidationResult
    ) -> None:
        """
        Soft checks:
        - positive post_request_script should have at least one pm.test() call.
        - Each negative entry's technique should be "EP" or "BVA".
        - Warn if negative_tests_array is empty (no coverage).
        """
        post = output.positive_test.post_request_script.strip()
        if post and "pm.test(" not in post:
            result.warnings.append(
                "positive_test.post_request_script does not contain any "
                "'pm.test()' calls. The LLM may have misunderstood the task."
            )

        if not output.negative_tests_array:
            result.warnings.append(
                "negative_tests_array is empty. "
                "No negative / boundary-value test coverage was generated."
            )

        for i, entry in enumerate(output.negative_tests_array):
            if not isinstance(entry, NegativeTestScenario):
                continue
            if entry.technique not in _VALID_TECHNIQUES:
                result.warnings.append(
                    f"negative_tests_array[{i}].technique is '{entry.technique}', "
                    f"expected one of {sorted(_VALID_TECHNIQUES)}."
                )
