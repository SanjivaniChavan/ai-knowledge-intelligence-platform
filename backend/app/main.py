
from fastapi import FastAPI

from backend.app.api.conversations import router as conversations_router
from backend.app.api.documents import router as documents_router
from backend.app.api.search import router as search_router
from backend.app.api.ask import router as ask_router

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging, get_logger


# Initialize application logging
setup_logging()
logger = get_logger(__name__)


# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "An AI-powered knowledge intelligence platform "
        "with advanced RAG, persistent conversational memory, "
        "and agentic document intelligence."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)


# Register document upload router
app.include_router(
    documents_router,
    prefix=settings.API_PREFIX,
)


# Register semantic search router
app.include_router(
    search_router,
    prefix=settings.API_PREFIX,
)


# Register question-answering router
app.include_router(
    conversations_router,
    prefix="/api/v1",
)


logger.info("Knowledge Intelligence Platform initialized")


# Application root endpoint
@app.get("/", tags=["Application"])
async def root():
    logger.info("Application root endpoint accessed")

    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "message": "Welcome to the AI Knowledge Intelligence Platform",
        "status": "running",
    }


# Health check endpoint
@app.get(
    f"{settings.API_PREFIX}/health",
    tags=["Health"],
)
async def health_check():
    logger.info("Health check endpoint accessed")

    return {
        "status": "healthy",
        "service": "knowledge-intelligence-api",
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
    }

