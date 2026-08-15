import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from limiter import limiter

from routers.generate import router as generate_router
from services.job_store import purge_stale_jobs

logger = logging.getLogger(__name__)

# How long (seconds) a finished/failed job is kept in memory before eviction.
_JOB_TTL: int = int(os.getenv("JOB_TTL", 3600))       # default: 1 hour
# How often (seconds) the cleanup loop runs.
_CLEANUP_INTERVAL: int = int(os.getenv("JOB_CLEANUP_INTERVAL", 60))  # default: 1 min


async def _cleanup_loop() -> None:
    """Periodic background task: evict stale completed/failed jobs."""
    while True:
        await asyncio.sleep(_CLEANUP_INTERVAL)
        try:
            purge_stale_jobs(_JOB_TTL)
        except Exception:
            logger.exception("Error during stale-job cleanup.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background maintenance tasks on startup; cancel on shutdown."""
    cleanup_task = asyncio.create_task(_cleanup_loop())
    logger.info(
        "Job cleanup task started (TTL=%ds, interval=%ds).",
        _JOB_TTL,
        _CLEANUP_INTERVAL,
    )
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        logger.info("Job cleanup task stopped.")


app = FastAPI(
    title="Postman Test Generator",
    description=(
        "Upload an OpenAPI 3.x specification and receive a fully-built "
        "Postman Collection with AI-generated pre-request and test scripts."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(generate_router, prefix="/api/v1")

@app.get("/health", tags=["Ops"])
async def health_check() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}
