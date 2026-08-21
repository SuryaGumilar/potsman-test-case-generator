import asyncio
import ipaddress
import json
import logging
import os
import socket

import httpx
import yaml
from fastapi import APIRouter, HTTPException, Request, UploadFile, File, status
from fastapi.responses import StreamingResponse
from urllib.parse import urlparse

from limiter import limiter

from models.llm import GeneratedTestCase
from models.job import (
    JobState,
    JobStatus,
    PipelineStep,
    StatusEvent,
)
from models.requests import GenerateFromUrlRequest
from services.job_store import create_job, get_job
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

# Maximum allowed size for an OpenAPI spec (file upload or remote URL fetch)
MAX_SPEC_SIZE = 1 * 1024 * 1024  # 1 MB

# Maximum wall-clock time (seconds) allowed for a single job end-to-end.
# Covers the entire pipeline: parsing + all LLM calls + packaging.
# Configurable via JOB_TIMEOUT env var (default: 30 minutes).
JOB_TIMEOUT: int = int(os.getenv("JOB_TIMEOUT", 1800))

# Interval (seconds) between SSE keepalive comments sent to the client.
# Keeps the connection alive through proxies/load-balancers that close
# idle connections (e.g. Nginx default: 60 s, AWS ALB: 60 s).
_SSE_KEEPALIVE_INTERVAL: int = 25

# ---------------------------------------------------------------------------
# Global LLM rate limiter
# ---------------------------------------------------------------------------
import time as _time

_LLM_RATE_LOCK: asyncio.Lock = asyncio.Lock()
_LLM_LAST_CALL: float = 0.0          # monotonic timestamp of the last LLM call
_LLM_MIN_INTERVAL: float = float(os.getenv("LLM_MIN_INTERVAL", 4.5))  # seconds


async def _llm_rate_limit_wait() -> None:
    """
    Acquire the global LLM rate-limit lock, sleep for however long is still
    needed to honour ``_LLM_MIN_INTERVAL``, stamp the new call time, then
    release the lock.

    The actual LLM network call must happen *outside* this function (and
    therefore outside the lock) so that the lock is held only for the
    scheduling decision, not for the full round-trip duration.
    """
    global _LLM_LAST_CALL
    async with _LLM_RATE_LOCK:
        now = _time.monotonic()
        gap = _LLM_MIN_INTERVAL - (now - _LLM_LAST_CALL)
        if gap > 0:
            logger.debug("Global LLM rate limiter: waiting %.2f s…", gap)
            await asyncio.sleep(gap)
        _LLM_LAST_CALL = _time.monotonic()


# SSRF protection
# Networks that must never be reached from this service
_BLOCKED_NETWORKS: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = [
    # IPv4
    ipaddress.ip_network("0.0.0.0/8"),        # "This" network
    ipaddress.ip_network("10.0.0.0/8"),        # Private-use (RFC 1918)
    ipaddress.ip_network("100.64.0.0/10"),     # Shared address (RFC 6598)
    ipaddress.ip_network("127.0.0.0/8"),       # Loopback
    ipaddress.ip_network("169.254.0.0/16"),    # Link-local / cloud metadata
    ipaddress.ip_network("172.16.0.0/12"),     # Private-use (RFC 1918)
    ipaddress.ip_network("192.168.0.0/16"),    # Private-use (RFC 1918)
    ipaddress.ip_network("192.0.0.0/24"),      # IETF Protocol Assignments
    ipaddress.ip_network("192.0.2.0/24"),      # TEST-NET-1
    ipaddress.ip_network("198.18.0.0/15"),     # Benchmarking
    ipaddress.ip_network("198.51.100.0/24"),   # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),    # TEST-NET-3
    ipaddress.ip_network("240.0.0.0/4"),       # Reserved (future use)
    ipaddress.ip_network("255.255.255.255/32"), # Broadcast
    # IPv6
    ipaddress.ip_network("::1/128"),           # Loopback
    ipaddress.ip_network("fc00::/7"),          # Unique local (RFC 4193)
    ipaddress.ip_network("fe80::/10"),         # Link-local
    ipaddress.ip_network("::/128"),            # Unspecified
]


def _assert_public_host(hostname: str) -> None:
    """
    Resolve *hostname* to all of its IP addresses and raise HTTPException(400)
    if any of them falls inside a blocked (private / reserved) network.

    This must be called *before* opening the HTTP connection so that DNS
    rebinding attacks are caught at the source.

    Raises
    ------
    HTTPException(400)
        When the hostname resolves to a blocked address.
    HTTPException(400)
        When the hostname cannot be resolved at all.
    """
    try:
        results = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot resolve host '{hostname}': {exc}",
        ) from exc

    for _family, _type, _proto, _canonname, sockaddr in results:
        raw_ip = sockaddr[0]  # (ip, port) or (ip, port, flow, scope)
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if any(addr in net for net in _BLOCKED_NETWORKS):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Requests to private or reserved addresses are not allowed "
                    f"('{hostname}' resolved to {raw_ip})."
                ),
            )


class _SSRFGuardTransport(httpx.AsyncBaseTransport):
    """
    Custom transport that checks the destination IP address after DNS resolution,
    preventing SSRF attacks during redirects.
    """
    def __init__(self, transport: httpx.AsyncBaseTransport):
        self.wrapped = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # Check the host after DNS resolution
        host = request.url.host
        _assert_public_host(host)
        return await self.wrapped.handle_async_request(request)

    async def aclose(self):
        await self.wrapped.aclose()


# Service singletons (swap for DI container when the app grows)
validator = OpenAPIValidator()
parser = OpenAPIParser()
sorter = EndpointSorter()
env_builder = EnvironmentBuilder()
prompt_prep = PromptPreparation()
test_gen = TestCaseGeneration()
ai_validator = AIOutputValidator()
collection_builder = CollectionBuilder()
downloader = Downloader()


# Internal helpers
def _sse_line(event: StatusEvent) -> str:
    """Serialise a StatusEvent as a single SSE data line (with trailing newlines)."""
    payload = event.model_dump_json(exclude_none=True)
    return f"data: {payload}\n\n"


async def _generate_with_retries(
    endpoint,
    prompt: str,
    job: JobState,
    index: int,
    total: int,
    *,
    max_retries: int = MAX_LLM_RETRIES,
) -> GeneratedTestCase | None:
    """
    Call the LLM for *endpoint*, validate the output, and retry up to
    *max_retries* times on validation or parsing failures.

    Pushes SSE events to *job* for every attempt.

    Returns
    -------
    GeneratedTestCase
        On success.
    None
        When all retries are exhausted (caller should skip this endpoint).
    """
    method = endpoint.method.value.upper()
    path = endpoint.path
    last_error: str = ""

    for attempt in range(1, max_retries + 1):
        if attempt == 1:
            await job.push(
                StatusEvent.endpoint_started(method, path, index, total, attempt)
            )
        else:
            await job.push(
                StatusEvent.endpoint_retrying(
                    method, path, index, total, attempt, last_error
                )
            )

        # Honour the global rate limit before every LLM attempt (including
        # retries).  The wait happens inside the lock so concurrent jobs
        # take turns rather than racing against the quota.
        await _llm_rate_limit_wait()

        # LLM call
        try:
            test_case = await test_gen.generate(endpoint, prompt)
        except RuntimeError as exc:
            # Network / auth errors from the LLM client — no point retrying
            last_error = str(exc)
            logger.error("LLM call failed for %s %s: %s", method, path, exc)
            # Treat as a permanent skip for this endpoint
            break
        except ValueError as exc:
            # Parsing the raw LLM response failed — worth retrying
            last_error = str(exc)
            logger.warning(
                "Attempt %d/%d — LLM response parse error for %s %s: %s",
                attempt, max_retries, method, path, exc,
            )
            continue

        # Validate AI output
        try:
            test_case.test_output = ai_validator.validate(test_case.test_output)
        except ValueError as exc:
            last_error = str(exc)
            logger.warning(
                "Attempt %d/%d — AI output validation failed for %s %s: %s",
                attempt, max_retries, method, path, exc,
            )
            continue

        # Success
        if attempt > 1:
            logger.info("Succeeded on attempt %d for %s %s.", attempt, method, path)
        await job.push(StatusEvent.endpoint_done(method, path, index, total))
        return test_case

    # All retries (or permanent failure) exhausted
    logger.warning("Skipping %s %s after all retries: %s", method, path, last_error)
    await job.push(
        StatusEvent.endpoint_skipped(method, path, index, total, last_error)
    )
    return None


async def _run_pipeline(
    job_id: str,
    spec_bytes: bytes,
    *,
    source_label: str = "uploaded file",
) -> None:
    """
    Background task: runs the full generation pipeline and pushes SSE events
    into the job's queue.  Never raises — all errors are emitted as
    ``fatal_error`` events.

    Parameters
    ----------
    job_id : str
        Identifier of the job created by the caller.
    spec_bytes : bytes
        Raw bytes of the OpenAPI specification (JSON or YAML).
    source_label : str
        Human-readable description of the spec origin used in SSE messages
        (e.g. ``"uploaded file"`` or ``"URL"``).  Defaults to ``"uploaded file"``.
    """
    job = get_job(job_id)
    job.status = JobStatus.RUNNING

    # Step 1 — Parse spec bytes (JSON, YAML, or YML)
    await job.push(
        StatusEvent.step_started(
            PipelineStep.PARSE_FILE,
            f"Parsing {source_label}…",
        )
    )
    spec = None
    try:
        # Attempt parsing as JSON first
        spec = json.loads(spec_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Fallback to YAML / YML parsing
        try:
            spec = yaml.safe_load(spec_bytes)
        except yaml.YAMLError as exc:
            await job.finish_error(
                f"Failed to parse {source_label} as JSON, YAML, or YML: {exc}",
                step=PipelineStep.PARSE_FILE,
            )
            return
    except Exception as exc:
        await job.finish_error(
            f"Failed to parse {source_label}: {exc}",
            step=PipelineStep.PARSE_FILE,
        )
        return

    if not isinstance(spec, dict):
        await job.finish_error(
            f"{source_label.capitalize()} did not deserialise to a valid JSON or YAML/YML object dictionary.",
            step=PipelineStep.PARSE_FILE,
        )
        return
    await job.push(StatusEvent.step_done(PipelineStep.PARSE_FILE, f"{source_label.capitalize()} parsed successfully."))

    # Step 2 — Validate OpenAPI spec
    await job.push(StatusEvent.step_started(PipelineStep.VALIDATE, "Validating OpenAPI spec…"))
    try:
        validator.validate(spec)
    except ValueError as exc:
        await job.finish_error(
            f"OpenAPI validation failed: {exc}",
            step=PipelineStep.VALIDATE,
        )
        return
    await job.push(StatusEvent.step_done(PipelineStep.VALIDATE, "OpenAPI spec is valid."))

    # Step 3 — Parse spec into endpoint models
    await job.push(StatusEvent.step_started(PipelineStep.PARSE_SPEC, "Extracting endpoints…"))
    try:
        endpoints = parser.parse(spec)
    except Exception as exc:
        await job.finish_error(
            f"Failed to parse OpenAPI spec: {exc}",
            step=PipelineStep.PARSE_SPEC,
        )
        return

    if not endpoints:
        await job.finish_error(
            "No valid endpoints found in the uploaded spec.",
            step=PipelineStep.PARSE_SPEC,
        )
        return

    await job.push(
        StatusEvent.step_done(
            PipelineStep.PARSE_SPEC,
            f"Found {len(endpoints)} endpoint(s).",
        )
    )

    # Step 4 — Sort endpoints
    await job.push(StatusEvent.step_started(PipelineStep.SORT, "Sorting endpoints…"))
    endpoints = sorter.sort(endpoints)
    await job.push(StatusEvent.step_done(PipelineStep.SORT, "Endpoints sorted."))

    # Step 5 — Build environment
    await job.push(StatusEvent.step_started(PipelineStep.ENVIRONMENT, "Building environment variables…"))
    environment = env_builder.build(spec, endpoints)
    await job.push(StatusEvent.step_done(PipelineStep.ENVIRONMENT, "Environment built."))

    # Step 6 — LLM loop
    await job.push(
        StatusEvent.step_started(
            PipelineStep.LLM_LOOP,
            f"Generating test cases for {len(endpoints)} endpoint(s)…",
        )
    )

    generated_cases: list[GeneratedTestCase] = []
    failed_endpoints: list[str] = []
    total = len(endpoints)

    for i, endpoint in enumerate(endpoints, 1):
        logger.info(
            "Processing endpoint %d/%d: %s %s",
            i, total,
            endpoint.method.value.upper(),
            endpoint.path,
        )
        prompt = prompt_prep.prepare(endpoint)
        test_case = await _generate_with_retries(
            endpoint, prompt, job, index=i, total=total
        )
        if test_case is not None:
            generated_cases.append(test_case)
        else:
            failed_endpoints.append(
                f"{endpoint.method.value.upper()} {endpoint.path}"
            )

    if not generated_cases:
        await job.finish_error(
            "All endpoints failed LLM generation. "
            f"Failed: {', '.join(failed_endpoints)}",
            step=PipelineStep.LLM_LOOP,
        )
        return

    if failed_endpoints:
        logger.warning(
            "%d endpoint(s) skipped due to LLM failures: %s",
            len(failed_endpoints),
            ", ".join(failed_endpoints),
        )

    await job.push(
        StatusEvent.step_done(
            PipelineStep.LLM_LOOP,
            f"Generated test cases for {len(generated_cases)}/{total} endpoint(s)"
            + (
                f" ({len(failed_endpoints)} skipped: {', '.join(failed_endpoints)})."
                if failed_endpoints
                else "."
            ),
        )
    )

    # Step 7 — Build Postman collection
    await job.push(StatusEvent.step_started(PipelineStep.BUILD_COLLECTION, "Assembling Postman collection…"))
    collection_name = spec.get("info", {}).get("title", "Untitled API") + " Tests"
    try:
        collection = collection_builder.build(
            collection_name=collection_name,
            test_cases=generated_cases,
            environment=environment,
        )
    except Exception as exc:
        await job.finish_error(
            f"Failed to build Postman collection: {exc}",
            step=PipelineStep.BUILD_COLLECTION,
        )
        return
    await job.push(StatusEvent.step_done(PipelineStep.BUILD_COLLECTION, "Postman collection assembled."))

    # Step 8 — Package ZIP
    await job.push(StatusEvent.step_started(PipelineStep.PACKAGE, "Packaging ZIP archive…"))
    try:
        zip_buffer = downloader.package_zip_bytes(
            collection=collection,
            environment=environment,
            base_name=collection_name,
        )
        zip_bytes = zip_buffer.read()
    except Exception as exc:
        await job.finish_error(
            f"Failed to package ZIP: {exc}",
            step=PipelineStep.PACKAGE,
        )
        return

    zip_filename = f"{slugify(collection_name)}.zip"
    await job.push(StatusEvent.step_done(PipelineStep.PACKAGE, "ZIP archive ready."))

    # Done — store result and signal completion
    await job.finish_ok(zip_bytes, zip_filename, job_id)
    logger.info("Job %s completed successfully.", job_id)


async def _launch_pipeline(
    job_id: str,
    spec_bytes: bytes,
    *,
    source_label: str = "uploaded file",
) -> None:
    """
    Wrapper that runs ``_run_pipeline`` with a hard wall-clock timeout.

    If the pipeline exceeds ``JOB_TIMEOUT`` seconds the task is cancelled
    and a ``fatal_error`` SSE event is pushed so the client knows the job
    timed out rather than receiving a silent hang.
    """
    try:
        await asyncio.wait_for(
            _run_pipeline(job_id, spec_bytes, source_label=source_label),
            timeout=JOB_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.error(
            "Job %s timed out after %d s (JOB_TIMEOUT).", job_id, JOB_TIMEOUT
        )
        try:
            job = get_job(job_id)
            if job.status == JobStatus.RUNNING:
                await job.finish_error(
                    f"Job timed out: generation exceeded the {JOB_TIMEOUT}s limit. "
                    "Consider splitting your OpenAPI spec into smaller files."
                )
        except KeyError:
            pass  # job was already cleaned up


# Endpoints
@router.post(
    "/generate-tests",
    summary="Start Postman test-collection generation (file upload)",
    description=(
        "Upload an OpenAPI 3.x specification file (JSON or YAML). "
        "The service starts the generation pipeline in the background and "
        "immediately returns a ``job_id``. "
        "Poll ``GET /generate-tests/{job_id}/status`` with an SSE client "
        "to receive real-time progress events, then download the result "
        "from ``GET /generate-tests/{job_id}/download`` once the "
        "``complete`` event arrives. "
        "Alternatively, use ``POST /generate-tests/from-url`` to supply a "
        "URL instead of uploading a file."
    ),
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {
            "description": "Job accepted; pipeline running in the background.",
            "content": {
                "application/json": {
                    "example": {"job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"}
                }
            },
        }
    },
)
@limiter.limit("2/minute")
async def generate_tests(
    request: Request,
    file: UploadFile = File(
        ...,
        description="An OpenAPI 3.x specification file (.json or .yaml/.yml).",
    ),
) -> dict[str, str]:
    """Accept the file upload, create a job, and launch the pipeline."""
    spec_bytes = await file.read()

    if len(spec_bytes) > MAX_SPEC_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Uploaded file exceeds the {MAX_SPEC_SIZE // (1024 * 1024)} MB limit "
                f"(received {len(spec_bytes):,} bytes)."
            ),
        )

    job_id, _state = create_job()
    asyncio.create_task(
        _launch_pipeline(job_id, spec_bytes, source_label="uploaded file")
    )
    logger.info("Job %s created for file '%s'.", job_id, file.filename)
    return {"job_id": job_id}


@router.post(
    "/generate-tests/from-url",
    summary="Start Postman test-collection generation (URL)",
    description=(
        "Provide a publicly accessible URL pointing to an OpenAPI 3.x "
        "specification (JSON or YAML). "
        "The service fetches the spec, starts the generation pipeline in "
        "the background, and immediately returns a ``job_id``. "
        "Poll ``GET /generate-tests/{job_id}/status`` with an SSE client "
        "to receive real-time progress events, then download the result "
        "from ``GET /generate-tests/{job_id}/download`` once the "
        "``complete`` event arrives."
    ),
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {
            "description": "Job accepted; pipeline running in the background.",
            "content": {
                "application/json": {
                    "example": {"job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"}
                }
            },
        },
        400: {
            "description": (
                "The URL is invalid, the request scheme is not HTTP/HTTPS, "
                "or the host resolves to a private/reserved address (SSRF protection)."
            )
        },
        422: {"description": "Request body validation failed."},
        502: {"description": "Failed to fetch the spec from the remote URL."},
    },
)
@limiter.limit("2/minute")
async def generate_tests_from_url(
    request: Request,
    body: GenerateFromUrlRequest,
) -> dict[str, str]:
    """
    Fetch an OpenAPI spec from a remote URL, create a job, and launch the
    generation pipeline.
    """
    url = str(body.url)

    parsed_url = urlparse(url)

    # Validate scheme up-front so we can return a clean 400 immediately
    if parsed_url.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only http:// and https:// URLs are supported.",
        )

    if not parsed_url.path.lower().endswith((".json", ".yaml", ".yml")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .json, .yaml, and .yml OpenAPI files are supported.",
        )

    _assert_public_host(parsed_url.hostname or "")

    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=30.0,
        ) as client:
            # Reject oversized responses before reading the body
            head_response = await client.head(url)
            content_length = head_response.headers.get("content-length")
            if content_length and int(content_length) > MAX_SPEC_SIZE:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=(
                        f"Remote spec exceeds the {MAX_SPEC_SIZE // (1024 * 1024)} MB limit "
                        f"(Content-Length: {int(content_length):,} bytes)."
                    ),
                )

            # Manual redirect loop — re-check SSRF on every hop
            max_redirects = 3
            hops = 0
            current_url = url
            while True:
                response = await client.get(current_url)
                if response.is_redirect and hops < max_redirects:
                    redirect_target = str(response.headers.get("location", ""))
                    redirect_parsed = urlparse(redirect_target)
                    _assert_public_host(redirect_parsed.hostname or "")
                    current_url = redirect_target
                    hops += 1
                else:
                    response.raise_for_status()
                    break

        spec_bytes = response.content

        # Post-read guard for servers that omit Content-Length
        if len(spec_bytes) > MAX_SPEC_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"Remote spec exceeds the {MAX_SPEC_SIZE // (1024 * 1024)} MB limit "
                    f"(received {len(spec_bytes):,} bytes)."
                ),
            )

    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                f"Remote server returned HTTP {exc.response.status_code} "
                f"when fetching '{url}'."
            ),
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch spec from '{url}': {exc}",
        ) from exc

    job_id, _state = create_job()
    asyncio.create_task(
        _launch_pipeline(job_id, spec_bytes, source_label=f"spec from URL ({url})")
    )
    logger.info("Job %s created for URL '%s'.", job_id, url)
    return {"job_id": job_id}


@router.get(
    "/generate-tests/{job_id}/status",
    summary="Stream real-time pipeline status via Server-Sent Events",
    description=(
        "Connect with an SSE-capable client (``EventSource`` in browsers, "
        "``curl -N``, etc.). "
        "The server pushes one JSON event per ``data:`` line until a "
        "terminal event (``complete`` or ``fatal_error``) is received. "
        "Each payload matches the ``StatusEvent`` schema."
    ),
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Continuous stream of StatusEvent JSON objects.",
        },
        404: {"description": "Job not found."},
    },
)
async def stream_status(job_id: str) -> StreamingResponse:
    """Open an SSE stream for *job_id* and forward events until the job ends."""
    try:
        job = get_job(job_id)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    async def event_generator():
        while True:
            try:
                # Use a timeout so we can emit periodic keepalive comments.
                # SSE comment lines (starting with ':') are ignored by clients
                # but reset the idle timer on proxies and load balancers.
                item = await asyncio.wait_for(
                    job.queue.get(),
                    timeout=_SSE_KEEPALIVE_INTERVAL,
                )
            except asyncio.TimeoutError:
                # No event arrived within the keepalive window — send a
                # harmless SSE comment to keep the TCP connection alive.
                yield ": keepalive\n\n"
                continue

            if job.is_sentinel(item):
                # Signal the browser that the stream is done
                yield "event: close\ndata: {}\n\n"
                break
            yield _sse_line(item)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            # Prevent proxies / CDNs from buffering the stream
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get(
    "/generate-tests/{job_id}/download",
    summary="Download the generated Postman ZIP archive",
    description=(
        "Call this endpoint **after** receiving a ``complete`` event on the "
        "status stream. Returns the ZIP archive containing the Postman "
        "Collection and Environment JSON files."
    ),
    responses={
        200: {
            "content": {"application/zip": {}},
            "description": "ZIP archive with Postman Collection + Environment.",
        },
        404: {"description": "Job not found."},
        409: {"description": "Job is not yet complete or has failed."},
    },
)
async def download_result(job_id: str) -> StreamingResponse:
    """Stream the finished ZIP for *job_id*."""
    try:
        job = get_job(job_id)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    if job.status == JobStatus.FAILED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job '{job_id}' failed: {job.error}",
        )

    if job.status != JobStatus.COMPLETE or job.zip_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job '{job_id}' is not yet complete (status: {job.status}).",
        )

    import io

    return StreamingResponse(
        io.BytesIO(job.zip_bytes),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{job.zip_filename}"',
        },
    )
