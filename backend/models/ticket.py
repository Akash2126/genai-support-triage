"""
backend/models/ticket.py
────────────────────────
Pydantic request / response models used across FastAPI routes.
"""

from __future__ import annotations
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


# ── Inbound ───────────────────────────────────────────────────────────────────

class TicketInput(BaseModel):
    """Payload sent by the client to create / process a ticket."""
    text: str = Field(..., min_length=5, description="Raw support ticket text")


# ── Similar ticket snippet returned inside TicketResponse ────────────────────

class SimilarTicket(BaseModel):
    ticket_id: str
    summary:   str
    category:  str
    score:     float   # cosine similarity 0–1


# ── Outbound ──────────────────────────────────────────────────────────────────

class TicketResponse(BaseModel):
    """Full analysis returned to the client after processing a ticket."""
    ticket_id:          str
    original_text:      str
    translated_text:    Optional[str]       = None
    language:           str                 = "en"

    # Classification
    categories:         List[str]
    primary_category:   str
    confidence_score:     float               = 0.5
    sentiment_confidence:   float             = 0.5

    # Sentiment & urgency
    sentiment:          str                 # Positive / Negative / Neutral
    sentiment_score:    float               # −1.0 → +1.0
    urgency:            str                 # High / Medium / Low
    urgency_reason:     str                 = ""

    # Insights
    summary:            str
    suggested_response: str

    # SLA
    sla_hours:          int
    sla_deadline:       datetime

    # Escalation
    is_escalated:       bool                = False
    escalation_reason:  Optional[str]       = None

    # RAG
    similar_tickets:    List[SimilarTicket] = []

    created_at:         datetime


# ── Feedback ──────────────────────────────────────────────────────────────────

class FeedbackInput(BaseModel):
    ticket_id: str
    rating:    int   = Field(..., ge=-1, le=1,
                             description="1 = 👍  (helpful), -1 = 👎 (not helpful)")
    comment:   Optional[str] = None


class FeedbackResponse(BaseModel):
    message:   str
    ticket_id: str
    rating:    int


# ── Dashboard ─────────────────────────────────────────────────────────────────

class DashboardStats(BaseModel):
    total_tickets:       int
    open_tickets:        int
    escalated_tickets:   int
    category_dist:       dict   # {category: count}
    urgency_dist:        dict   # {urgency: count}
    sentiment_dist:      dict   # {sentiment: count}
    avg_sla_hours:       float
    recent_tickets:      List[dict]


# ── List endpoint ─────────────────────────────────────────────────────────────

class TicketListItem(BaseModel):
    ticket_id:        str
    primary_category: str
    urgency:          str
    sentiment:        str
    summary:          str
    is_escalated:     bool
    status:           str
    created_at:       datetime
