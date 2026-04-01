"""
backend/services/sla.py
────────────────────────
Rule-based SLA (Service Level Agreement) prediction.

Logic
─────
Base SLA is determined by the ticket's primary category.
An urgency multiplier then adjusts the base:
  High   → 0.5× (response time halved — more urgent)
  Medium → 1.0× (unchanged)
  Low    → 1.5× (extended — lower priority)
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Tuple

from backend.config import SLA_RULES, URGENCY_MULTIPLIERS


def predict_sla(primary_category: str, urgency: str) -> Tuple[int, datetime]:
    """
    Calculate the SLA resolution hours and the absolute deadline.

    Parameters
    ----------
    primary_category : e.g. "Billing", "Technical", "General", …
    urgency          : "High", "Medium", or "Low"

    Returns
    -------
    (sla_hours: int, deadline: datetime)
    """
    # Base hours from category rule (fallback to 72 h)
    base_hours: int = SLA_RULES.get(primary_category, 72)

    # Apply urgency multiplier
    multiplier: float = URGENCY_MULTIPLIERS.get(urgency, 1.0)
    adjusted_hours: int = max(1, math.ceil(base_hours * multiplier))

    # Compute absolute deadline from now (UTC)
    deadline: datetime = datetime.utcnow() + timedelta(hours=adjusted_hours)

    return adjusted_hours, deadline


def format_sla_display(sla_hours: int) -> str:
    """Return a human-readable SLA string, e.g. '24 hours', '3 days'."""
    if sla_hours < 24:
        return f"{sla_hours} hour{'s' if sla_hours != 1 else ''}"
    days = sla_hours / 24
    if days == int(days):
        d = int(days)
        return f"{d} day{'s' if d != 1 else ''}"
    return f"{sla_hours} hours ({days:.1f} days)"
