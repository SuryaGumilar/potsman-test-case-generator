from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.generate import router as generate_router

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
