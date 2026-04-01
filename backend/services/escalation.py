"""
backend/services/escalation.py
────────────────────────────────
Auto-escalation engine.

A ticket is escalated when ANY of these conditions are met:
  1. Urgency  == "High"
  2. Sentiment == "Negative" AND sentiment_score <= -0.5
  3. Category  is one of the critical categories AND urgency != "Low"

When escalated, an optional LLM call generates a human-readable reason.
Falls back to a template string if Gemini is unavailable.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from prompts.prompt_templates import ESCALATION_REASON_PROMPT

logger = logging.getLogger(__name__)

# Categories that trigger escalation when urgency is not Low
_CRITICAL_CATEGORIES = {"Billing", "Technical", "Bug Report", "Account"}


def _build_fallback_reason(urgency: str, sentiment: str,
                            category: str) -> str:
    """Generate a rule-based reason string without an LLM."""
    reasons = []
    if urgency == "High":
        reasons.append("ticket marked High urgency")
    if sentiment == "Negative":
        reasons.append("negative customer sentiment detected")
    if category in _CRITICAL_CATEGORIES:
        reasons.append(f"critical category ({category})")
    return (
        "Auto-escalated due to: " + "; ".join(reasons) + "."
        if reasons
        else "Auto-escalated based on triage rules."
    )


def check_escalation(
    urgency: str,
    sentiment: str,
    sentiment_score: float,
    primary_category: str,
    summary: str,
    gemini_model=None,
) -> Tuple[bool, Optional[str]]:
    """
    Decide whether a ticket should be escalated and, if so, generate a reason.

    Parameters
    ----------
    urgency, sentiment, sentiment_score, primary_category, summary
        — All derived from earlier classification / sentiment steps.
    gemini_model
        — Optional; used to generate a richer escalation reason.

    Returns
    -------
    (is_escalated: bool, escalation_reason: str | None)
    """
    is_escalated = False
    reasons: list[str] = []

    # Rule 1 — High urgency always escalates
    if urgency == "High":
        is_escalated = True
        reasons.append("High urgency")

    # Rule 2 — Very negative sentiment escalates
    if sentiment == "Negative" and sentiment_score <= -0.5:
        is_escalated = True
        reasons.append("Strong negative sentiment")

    # Rule 3 — Critical category + non-low urgency escalates
    if primary_category in _CRITICAL_CATEGORIES and urgency != "Low":
        is_escalated = True
        reasons.append(f"Critical category ({primary_category})")

    if not is_escalated:
        return False, None

    # ── Generate escalation reason ────────────────────────────────────────────
    if gemini_model is not None:
        prompt = ESCALATION_REASON_PROMPT.format(
            urgency=urgency,
            sentiment=sentiment,
            category=primary_category,
            summary=summary,
        )
        try:
            response = gemini_model.generate_content(prompt)
            return True, response.text.strip()
        except Exception as exc:
            logger.warning("LLM escalation reason failed: %s", exc)

    # Fallback reason
    reason = _build_fallback_reason(urgency, sentiment, primary_category)
    return True, reason
