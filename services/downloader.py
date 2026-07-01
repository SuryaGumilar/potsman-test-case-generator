"""
Module 9 — Downloader

Packages the generated Postman Collection JSON and Environment JSON
into a single ZIP archive and provides an in-memory ``BytesIO`` buffer
or a persisted file path for streaming back to the client.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

from utils.helpers import slugify

logger = logging.getLogger(__name__)


class Downloader:
    """
    Handles packaging and persistence of generated artefacts.

    Two modes of operation:

    1. **In-memory** — :meth:`package_zip_bytes` returns a ``BytesIO``
       buffer ready to be passed to FastAPI's ``StreamingResponse``.
    2. **On-disk** — :meth:`save` writes the ZIP to the configured
       output directory and returns a download URL.
    """

    def __init__(self, output_dir: str = "generated_collections") -> None:
        self._output_dir = Path(output_dir)

    # ------------------------------------------------------------------
    # In-memory ZIP (preferred for streaming responses)
    # ------------------------------------------------------------------

    def package_zip_bytes(
        self,
        collection: dict[str, Any],
        environment: dict[str, Any],
        base_name: str,
    ) -> io.BytesIO:
        """
        Create an in-memory ZIP containing the collection and environment
        JSON files.

        Parameters
        ----------
        collection : dict[str, Any]
            The full Postman Collection dict.
        environment : dict[str, Any]
            The Postman Environment dict.
        base_name : str
            Human-readable name used to derive filenames inside the ZIP.

        Returns
        -------
        io.BytesIO
            A seeked-to-zero buffer containing the ZIP archive.
        """
        slug = slugify(base_name)
        collection_filename = f"{slug}.postman_collection.json"
        environment_filename = f"{slug}.postman_environment.json"

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                collection_filename,
                json.dumps(collection, indent=2, ensure_ascii=False),
            )
            zf.writestr(
                environment_filename,
                json.dumps(environment, indent=2, ensure_ascii=False),
            )

        buf.seek(0)
        logger.info(
            "Packaged ZIP (%d bytes) with '%s' and '%s'.",
            buf.getbuffer().nbytes,
            collection_filename,
            environment_filename,
        )
        return buf

    # ------------------------------------------------------------------
    # On-disk ZIP
    # ------------------------------------------------------------------

    def save(
        self,
        collection: dict[str, Any],
        environment: dict[str, Any],
        filename: str,
    ) -> str:
        """
        Persist the collection and environment as a ZIP file on disk.

        Parameters
        ----------
        collection : dict[str, Any]
            The full Postman Collection dict.
        environment : dict[str, Any]
            The Postman Environment dict.
        filename : str
            Desired base name (without extension).

        Returns
        -------
        str
            Relative URL path to the saved ZIP file
            (e.g. ``/download/petstore-tests.zip``).
        """
        self._output_dir.mkdir(parents=True, exist_ok=True)

        slug = slugify(filename)
        zip_filename = f"{slug}.zip"
        zip_path = self._output_dir / zip_filename

        buf = self.package_zip_bytes(collection, environment, filename)
        zip_path.write_bytes(buf.getvalue())

        logger.info("Saved ZIP to %s", zip_path.resolve())
        return f"/download/{zip_filename}"

    # ------------------------------------------------------------------
    # File retrieval
    # ------------------------------------------------------------------

    def get_file_path(self, filename: str) -> Path:
        """
        Return the absolute ``Path`` for a previously-saved file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        path = self._output_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"File '{filename}' not found in {self._output_dir.resolve()}."
            )
        return path.resolve()
