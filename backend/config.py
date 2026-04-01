"""
backend/config.py
─────────────────
Centralised configuration.  All API keys and runtime settings are loaded
from environment variables (or a .env file via python-dotenv).
"""

import os
from dotenv import load_dotenv

# Load .env file if present (safe no-op if the file doesn't exist)
load_dotenv()

# ── AI Services ────────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str   = os.getenv("GROQ_MODEL", "llama3-70b-8192")

# ── Gemini ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str   = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# ── Pinecone ──────────────────────────────────────────────────────────────────
PINECONE_API_KEY:    str = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENV:        str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "support-tickets")

# ── Embedding model (sentence-transformers) ────────────────────────────────────
EMBEDDING_MODEL: str  = "all-MiniLM-L6-v2"
EMBEDDING_DIM:   int  = 384

# ── Database ──────────────────────────────────────────────────────────────────
DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./database/db.sqlite3")

# ── Server ────────────────────────────────────────────────────────────────────
BACKEND_HOST: str = os.getenv("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))

# ── Ticket categories recognised by the system ────────────────────────────────
VALID_CATEGORIES = [
    "Billing",
    "Technical",
    "Account",
    "Bug Report",
    "Feature Request",
    "Shipping",
    "Refund",
    "Password Reset",
    "General",
    "Other",
]

# ── SLA rules (hours) ─────────────────────────────────────────────────────────
SLA_RULES: dict = {
    "Billing":         24,
    "Technical":       48,
    "Bug Report":      36,
    "Account":         24,
    "Password Reset":  12,
    "Refund":          48,
    "Shipping":        72,
    "Feature Request": 168,   # 1 week
    "General":         72,
    "Other":           72,
}

# Urgency multipliers applied to the base SLA
URGENCY_MULTIPLIERS: dict = {
    "High":   0.5,   # Halve the SLA
    "Medium": 1.0,
    "Low":    1.5,
}
