"""
backend/services/sentiment.py
──────────────────────────────
Sentiment analysis and urgency detection.

Primary path  : Gemini LLM (structured JSON output).
Fallback path : Keyword-based heuristic engine.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict

from prompts.prompt_templates import SENTIMENT_URGENCY_PROMPT

logger = logging.getLogger(__name__)

# ── Keyword dictionaries for the fallback engine ──────────────────────────────

_NEGATIVE_WORDS = {
    "angry", "furious", "terrible", "awful", "horrible", "worst", "hate",
    "disgusted", "frustrated", "unacceptable", "useless", "broken",
    "disappointed", "ridiculous", "pathetic", "waste", "fraud", "scam",
    "lied", "cheated", "outrageous", "demand", "immediately",
    # Hinglish negative markers
    "bekar", "bakwas", "ganda", "kharab", "bura", "cheat",
}

_POSITIVE_WORDS = {
    "great", "excellent", "amazing", "love", "perfect", "fantastic",
    "wonderful", "helpful", "happy", "satisfied", "glad", "appreciate",
    "thank", "thanks", "awesome", "good", "nice", "pleased",
}

_HIGH_URGENCY_WORDS = {
    "urgent", "immediately", "asap", "critical", "emergency", "down",
    "outage", "losing money", "production", "broken", "not working",
    "deadline", "escalate", "complaint", "legal", "lawsuit", "sue",
    "blocked", "unable to", "cannot access", "serious",
}

_LOW_URGENCY_WORDS = {
    "whenever", "no rush", "eventually", "some day", "nice to have",
    "suggestion", "feedback", "general question", "curious",
}


def _keyword_sentiment_urgency(text: str) -> Dict[str, Any]:
    """Heuristic fallback when Gemini is unavailable."""
    text_lower = text.lower()
    words      = set(re.findall(r"\b\w+\b", text_lower))

    neg_hits = words & _NEGATIVE_WORDS
    pos_hits = words & _POSITIVE_WORDS
    urg_hits = words & _HIGH_URGENCY_WORDS
    low_hits = words & _LOW_URGENCY_WORDS

    # Sentiment
    if len(neg_hits) > len(pos_hits):
        sentiment, score = "Negative", -0.6
    elif len(pos_hits) > len(neg_hits):
        sentiment, score = "Positive", 0.6
    else:
        sentiment, score = "Neutral", 0.0

    # Urgency
    if urg_hits:
        urgency = "High"
        reason  = f"Detected urgency keywords: {', '.join(list(urg_hits)[:3])}"
    elif low_hits:
        urgency = "Low"
        reason  = "No urgency signals detected."
    else:
        urgency = "Medium"
        reason  = "Standard priority — no explicit urgency signals."

    sentiment_hits = len(neg_hits) + len(pos_hits)
    sentiment_conf = min(0.9, 0.4 + sentiment_hits / 20.0)
    return {
        "sentiment":          sentiment,
        "sentiment_score":    score,
        "sentiment_confidence": sentiment_conf,
        "urgency":            urgency,
        "urgency_reason":     reason,
    }


def _parse_json_response(raw: str) -> Dict[str, Any]:
    raw = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError(f"No JSON in response: {raw[:200]}")


def analyse_sentiment_urgency(text: str, gemini_model=None) -> Dict[str, Any]:
    """
    Detect sentiment (Positive / Negative / Neutral) and urgency
    (High / Medium / Low) of a support ticket.

    Returns
    -------
    {
        "sentiment":       str,
        "sentiment_score": float,   # -1.0 → +1.0
        "urgency":         str,
        "urgency_reason":  str,
    }
    """
    # ── LLM path ──────────────────────────────────────────────────────────────
    if gemini_model is not None:
        prompt = SENTIMENT_URGENCY_PROMPT.format(ticket_text=text)
        try:
            response = gemini_model.generate_content(prompt)
            result   = _parse_json_response(response.text)

            sentiment = result.get("sentiment", "Neutral")
            if sentiment not in ("Positive", "Negative", "Neutral"):
                sentiment = "Neutral"

            urgency = result.get("urgency", "Medium")
            if urgency not in ("High", "Medium", "Low"):
                urgency = "Medium"

            sentiment_conf = abs(float(result.get("sentiment_score", 0.0))) * 0.95 + 0.05
            return {
                "sentiment":         sentiment,
                "sentiment_score":   float(result.get("sentiment_score", 0.0)),
                "sentiment_confidence": sentiment_conf,
                "urgency":           urgency,
                "urgency_reason":    result.get("urgency_reason", ""),
            }

        except Exception as exc:
            logger.warning("LLM sentiment/urgency failed (%s); using fallback.", exc)

    # ── Keyword fallback ──────────────────────────────────────────────────────
    return _keyword_sentiment_urgency(text)
