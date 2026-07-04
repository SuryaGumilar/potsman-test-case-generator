"""
/generate-tests router — the single public endpoint that accepts an
OpenAPI spec file and returns a ZIP archive containing the Postman
Collection and Environment JSON files.
"""

from __future__ import annotations

import asyncio
import logging

import yaml
from fastapi import APIRouter, HTTPException, UploadFile, File, status
from fastapi.responses import StreamingResponse

from models.llm import GeneratedTestCase
from services.openapi_validator import OpenAPIValidator
from services.openapi_parser import OpenAPIParser
from services.endpoint_sorter import EndpointSorter
from services.environment_builder import EnvironmentBuilder
from services.prompt_preparation import PromptPreparation
from services.test_case_generation import TestCaseGeneration
from services.ai_output_validator import AIOutputValidator
from services.collection_builder import CollectionBuilder
from services.downloader import Downloader
from utils.helpers import slugify

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Generation"])

# Maximum number of LLM retries per endpoint when validation fails
MAX_LLM_RETRIES = 3

# ---------------------------------------------------------------------------
# Service singletons (swap for DI container when the app grows)
# ---------------------------------------------------------------------------
validator = OpenAPIValidator()
parser = OpenAPIParser()
sorter = EndpointSorter()
env_builder = EnvironmentBuilder()
prompt_prep = PromptPreparation()
test_gen = TestCaseGeneration()
ai_validator = AIOutputValidator()
collection_builder = CollectionBuilder()
downloader = Downloader()


# ---------------------------------------------------------------------------
# LLM processing loop with retry
# ---------------------------------------------------------------------------

async def _generate_with_retries(
    endpoint,
    prompt: str,
    *,
    max_retries: int = MAX_LLM_RETRIES,
) -> GeneratedTestCase:
    """
    Call the LLM for *endpoint*, validate the output, and retry up to
    *max_retries* times on validation or parsing failures.

    Raises
    ------
    HTTPException (502)
        If all retries are exhausted without a valid result.
    HTTPException (502)
        If the LLM call itself fails (network / auth error).
    """
    last_error: str = ""

    for attempt in range(1, max_retries + 1):
        # ── LLM call ─────────────────────────────────────────────────
        try:
            test_case = await test_gen.generate(endpoint, prompt)
        except RuntimeError as exc:
            # Network / auth errors from the LLM client — no point retrying
            logger.error(
                "LLM call failed for %s %s: %s",
                endpoint.method.value.upper(),
                endpoint.path,
                exc,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"LLM service error for "
                    f"{endpoint.method.value.upper()} {endpoint.path}: {exc}"
                ),
            )
        except ValueError as exc:
            # Parsing the raw LLM response failed — worth retrying
            last_error = str(exc)
            logger.warning(
                "Attempt %d/%d — LLM response parse error for %s %s: %s",
                attempt,
                max_retries,
                endpoint.method.value.upper(),
                endpoint.path,
                exc,
            )
            continue

        # ── Validate AI output ───────────────────────────────────────
        try:
            test_case.test_output = ai_validator.validate(
                test_case.test_output
            )
        except ValueError as exc:
            last_error = str(exc)
            logger.warning(
                "Attempt %d/%d — AI output validation failed for %s %s: %s",
                attempt,
                max_retries,
                endpoint.method.value.upper(),
                endpoint.path,
                exc,
            )
            continue

        # ── Success ──────────────────────────────────────────────────
        if attempt > 1:
            logger.info(
                "Succeeded on attempt %d for %s %s.",
                attempt,
                endpoint.method.value.upper(),
                endpoint.path,
            )
        return test_case

    # All retries exhausted
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=(
            f"LLM failed after {max_retries} attempts for "
            f"{endpoint.method.value.upper()} {endpoint.path}. "
            f"Last error: {last_error}"
        ),
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/generate-tests",
    summary="Generate Postman test collection from an OpenAPI 3.x spec",
    description=(
        "Upload an OpenAPI 3.x specification file (JSON or YAML). "
        "The service validates it, parses endpoints, generates test scripts "
        "via an LLM, and returns a downloadable ZIP archive containing "
        "the Postman Collection and Environment JSON files."
    ),
    responses={
        200: {
            "content": {"application/zip": {}},
            "description": (
                "A ZIP archive containing "
                "`<name>.postman_collection.json` and "
                "`<name>.postman_environment.json`."
            ),
        },
    },
)
async def generate_tests(
    file: UploadFile = File(
        ...,
        description="An OpenAPI 3.x specification file (.json or .yaml/.yml).",
    ),
) -> StreamingResponse:
    """
    Full pipeline:
    1. Read & deserialise uploaded file.
    2. Validate the spec structure.
    3. Parse into internal endpoint representations.
    4. Sort endpoints for logical test ordering.
    5. Build environment variables.
    6. For each endpoint: prepare prompt → call LLM → validate output (with retry).
    7. Assemble Postman Collection.
    8. Package Collection + Environment into a ZIP and stream back.
    """

    # --- 0. Read & deserialise -------------------------------------------
    content = await file.read()
    try:
        spec = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse uploaded file as JSON/YAML: {exc}",
        )

    if not isinstance(spec, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file did not deserialise to a JSON object.",
        )

    # --- 1. Validate -----------------------------------------------------
    try:
        validator.validate(spec)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"OpenAPI validation failed: {exc}",
        )

    # --- 2. Parse --------------------------------------------------------
    try:
        endpoints = parser.parse(spec)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse OpenAPI spec: {exc}",
        )

    if not endpoints:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No valid endpoints found in the uploaded spec.",
        )

    # --- 3. Sort ---------------------------------------------------------
    endpoints = sorter.sort(endpoints)

    # --- 4. Environment --------------------------------------------------
    environment = env_builder.build(spec, endpoints)

    # --- 5-6. LLM loop: prompt → generate → validate (with retry) -------
    generated_cases: list[GeneratedTestCase] = []

    for i, endpoint in enumerate(endpoints, 1):
        logger.info(
            "Processing endpoint %d/%d: %s %s",
            i,
            len(endpoints),
            endpoint.method.value.upper(),
            endpoint.path,
        )
        prompt = prompt_prep.prepare(endpoint)
        test_case = await _generate_with_retries(endpoint, prompt)
        generated_cases.append(test_case)

        # Cooldown between LLM calls to avoid rate-limiting
        if i < len(endpoints):
            logger.info(
                "Waiting 15 s before processing next endpoint (%d/%d done)…",
                i,
                len(endpoints),
            )
            await asyncio.sleep(15)

    logger.info(
        "Generated test scripts for %d/%d endpoints.",
        len(generated_cases),
        len(endpoints),
    )

    # --- 7. Build collection ---------------------------------------------
    collection_name = (
        spec.get("info", {}).get("title", "Untitled API") + " Tests"
    )
    collection = collection_builder.build(
        collection_name=collection_name,
        test_cases=generated_cases,
        environment=environment,
    )

    # --- 8. Package & stream ZIP -----------------------------------------
    zip_buffer = downloader.package_zip_bytes(
        collection=collection,
        environment=environment,
        base_name=collection_name,
    )

    zip_filename = f"{slugify(collection_name)}.zip"

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{zip_filename}"',
        },
    )
