"""
backend/main.py
────────────────
FastAPI application entry point.

Mounts all routers, configures CORS, and initialises the database on startup.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.utils.db import Base, engine   
from backend.utils.db import init_db
from backend.routes import tickets, dashboard, feedback, ai

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="GenAI Support Ticket Triage System",
    description=(
        "AI-powered support ticket triage: classification, sentiment analysis, "
        "SLA prediction, RAG-based response generation, and analytics dashboard."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (allow Streamlit frontend on any localhost port) ─────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Restrict in production to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup event ─────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Initialize database tables on startup."""
    logger.info("Initializing database...")
    init_db()
    logger.info("Database initialized.")



# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["health"])
async def health_check():
    return {
        "status": "success",
        "data": {"service": "GenAI Support Triage API", "status": "healthy"}
    }


# Include routers
app.include_router(tickets.router, prefix="/api/tickets", tags=["tickets"])
app.include_router(dashboard.router, prefix="/api/dashboard", tags=["dashboard"])
app.include_router(feedback.router, prefix="/api/feedback", tags=["feedback"])
app.include_router(ai.router, prefix="/api/ai", tags=["ai"])

app.include_router(
    dashboard.router,
    prefix="/api/dashboard",
    tags=["Dashboard"],
)

app.include_router(
    feedback.router,
    prefix="/api/feedback",
    tags=["Feedback"],
)

app.include_router(
    ai.router,
    prefix="/api/ai",
    tags=["AI"],
)
