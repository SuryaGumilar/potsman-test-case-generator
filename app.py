from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from routers.generate import router as generate_router

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Postman Test Generator",
    description=(
        "Upload an OpenAPI 3.x specification and receive a fully-built "
        "Postman Collection with AI-generated pre-request and test scripts."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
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
