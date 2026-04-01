"""
SQLAlchemy ORM setup for SQLite.
Defines database tables and all CRUD helper functions.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer,
    String, Text, create_engine, func,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import DATABASE_URL

# ── Engine & session factory ──────────────────────────────────────────────────

# Ensure the database directory exists
os.makedirs("database", exist_ok=True)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},   # required for SQLite
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ── ORM base ──────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ── ORM models ────────────────────────────────────────────────────────────────

class TicketDB(Base):
    """Stores every processed support ticket."""
    __tablename__ = "tickets"

    id                 = Column(Integer, primary_key=True, index=True)
    ticket_id          = Column(String(36),  unique=True, nullable=False, index=True)
    original_text      = Column(Text,        nullable=False)
    translated_text    = Column(Text,        nullable=True)
    language           = Column(String(10),  default="en")

    # ── Classification ────────────────────────────────────────────────────────
    categories         = Column(Text,        nullable=False)   # JSON string
    primary_category   = Column(String(50),  nullable=False)
    confidence_score   = Column(Float,       default=0.0)

    # ── Sentiment & urgency ───────────────────────────────────────────────────
    sentiment          = Column(String(20),  nullable=False)
    sentiment_score    = Column(Float,       default=0.0)
    sentiment_confidence = Column(Float,     default=0.0)
    urgency            = Column(String(20),  nullable=False)
    urgency_reason     = Column(Text,        nullable=True)

    # ── Insights ──────────────────────────────────────────────────────────────
    summary            = Column(Text,        nullable=False)
    suggested_response = Column(Text,        nullable=False)

    # ── SLA ───────────────────────────────────────────────────────────────────
    sla_hours          = Column(Integer,     default=72)
    sla_deadline       = Column(DateTime,    nullable=True)

    # ── Escalation ────────────────────────────────────────────────────────────
    is_escalated       = Column(Boolean,     default=False)
    escalation_reason  = Column(Text,        nullable=True)

    # ── Status & timestamps ───────────────────────────────────────────────────
    status             = Column(String(20),  default="Open")
    created_at         = Column(DateTime,    default=datetime.utcnow)
    updated_at         = Column(DateTime,    default=datetime.utcnow,
                                onupdate=datetime.utcnow)


class FeedbackDB(Base):
    """Stores thumbs-up / thumbs-down feedback linked to a ticket."""
    __tablename__ = "feedback"

    id         = Column(Integer, primary_key=True, index=True)
    ticket_id  = Column(String(36), nullable=False, index=True)
    rating     = Column(Integer,  nullable=False)   # 1 or -1
    comment    = Column(Text,     nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


# ── Table creation ────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables (idempotent)."""
    Base.metadata.create_all(bind=engine)


# ── Dependency helper for FastAPI ─────────────────────────────────────────────

def get_db():
    """Yield a database session; close it when the request is done."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── CRUD helpers ──────────────────────────────────────────────────────────────

def save_ticket(db: Session, ticket_data: Dict[str, Any]) -> TicketDB:
    """Insert a new ticket row and return the saved ORM object."""
    # Serialize the categories list to JSON string for storage
    if isinstance(ticket_data.get("categories"), list):
        ticket_data["categories"] = json.dumps(ticket_data["categories"])

    record = TicketDB(**ticket_data)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_ticket(db: Session, ticket_id: str) -> Optional[TicketDB]:
    """Fetch a single ticket by its UUID string."""
    return db.query(TicketDB).filter(TicketDB.ticket_id == ticket_id).first()


def list_tickets(db: Session, limit: int = 50, offset: int = 0) -> List[TicketDB]:
    """Return tickets ordered newest-first."""
    return (
        db.query(TicketDB)
        .order_by(TicketDB.created_at.desc())
        .limit(limit)
        .offset(offset)
        .all()
    )


def save_feedback(db: Session, ticket_id: str,
                  rating: int, comment: Optional[str] = None) -> FeedbackDB:
    """Insert a feedback row."""
    record = FeedbackDB(ticket_id=ticket_id, rating=rating, comment=comment)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_dashboard_stats(db: Session) -> Dict[str, Any]:
    """Aggregate statistics for the analytics dashboard."""
    total      = db.query(func.count(TicketDB.id)).scalar() or 0
    open_count = (db.query(func.count(TicketDB.id))
                  .filter(TicketDB.status == "Open").scalar() or 0)
    escalated  = (db.query(func.count(TicketDB.id))
                  .filter(TicketDB.is_escalated == True).scalar() or 0)
    avg_sla    = db.query(func.avg(TicketDB.sla_hours)).scalar() or 0.0

    # Category distribution
    cat_rows = (db.query(TicketDB.primary_category,
                         func.count(TicketDB.id).label("cnt"))
                .group_by(TicketDB.primary_category).all())
    cat_dist = {row.primary_category: row.cnt for row in cat_rows}

    # Urgency distribution
    urg_rows = (db.query(TicketDB.urgency,
                         func.count(TicketDB.id).label("cnt"))
                .group_by(TicketDB.urgency).all())
    urg_dist = {row.urgency: row.cnt for row in urg_rows}

    # Sentiment distribution
    sen_rows = (db.query(TicketDB.sentiment,
                         func.count(TicketDB.id).label("cnt"))
                .group_by(TicketDB.sentiment).all())
    sen_dist = {row.sentiment: row.cnt for row in sen_rows}

    # 5 most recent tickets (lightweight)
    recent = (db.query(TicketDB)
              .order_by(TicketDB.created_at.desc())
              .limit(5).all())
    recent_list = [
        {
            "ticket_id":       r.ticket_id,
            "primary_category": r.primary_category,
            "urgency":         r.urgency,
            "sentiment":       r.sentiment,
            "summary":         r.summary,
            "is_escalated":    r.is_escalated,
            "created_at":      r.created_at.isoformat() if r.created_at else "",
        }
        for r in recent
    ]

    return {
        "total_tickets":     total,
        "open_tickets":      open_count,
        "escalated_tickets": escalated,
        "category_dist":     cat_dist,
        "urgency_dist":      urg_dist,
        "sentiment_dist":    sen_dist,
        "avg_sla_hours":     round(float(avg_sla), 1),
        "recent_tickets":    recent_list,
    }
