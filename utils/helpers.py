"""
General-purpose helper functions used across multiple modules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> dict[str, Any]:
    """Read and return a JSON file as a dict."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(data: dict[str, Any], path: str | Path, indent: int = 2) -> None:
    """Write a dict to a JSON file with pretty-printing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False)


def slugify(text: str) -> str:
    """
    Convert a human-readable string to a filesystem-safe slug.

    >>> slugify("My Cool API v2.0")
    'my-cool-api-v2-0'
    """
    import re

    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s_]+", "-", text).strip("-")
