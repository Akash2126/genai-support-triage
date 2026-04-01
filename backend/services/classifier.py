from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List

from backend.config import VALID_CATEGORIES
from prompts.prompt_templates import CLASSIFICATION_PROMPT

logger = logging.getLogger(__name__)

# ── Keyword rules used in the fallback classifier ─────────────────────────────

_KEYWORD_RULES: Dict[str, List[str]] = {
    "Billing":         ["bill", "invoice", "charge", "payment", "subscription",
                        "price", "refund", "credit card", "overcharged", "fee"],
    "Technical":       ["error", "bug", "crash", "not working", "broken",
                        "fail", "down", "slow", "performance", "outage"],
    "Account":         ["login", "account", "profile", "access", "locked",
                        "suspend", "banned", "username", "email change"],
    "Password Reset":  ["password", "forgot", "reset", "can't login",
                        "cannot login", "locked out"],
    "Bug Report":      ["bug", "glitch", "unexpected", "regression",
                        "reproduce", "steps to reproduce"],
    "Feature Request": ["feature", "request", "suggestion", "would be nice",
                        "add", "support for", "enhancement"],
    "Shipping":        ["shipping", "delivery", "tracking", "package",
                        "order", "dispatch", "courier", "delayed"],
    "Refund":          ["refund", "money back", "return", "cancel order",
                        "chargeback"],
    "General":         ["question", "help", "how do i", "how to",
                        "information", "inquiry"],
}

_RULE_OVERRIDE_KEYWORDS: Dict[str, List[str]] = {
    "Billing": ["payment", "charged", "money deducted"],
    "Shipping": ["delivery", "order not received"],
}

def _keyword_classify(text: str) -> Dict[str, Any]:
    """
    Simple keyword-based multi-label classifier.
    Matches are case-insensitive.  Returns the same schema as the LLM path.
    """
    text_lower = text.lower()
    matched: List[str] = []

    for category, keywords in _KEYWORD_RULES.items():
        if any(kw in text_lower for kw in keywords):
            matched.append(category)

    if not matched:
        matched = ["General"]

    # Primary category = first match (highest precedence in _KEYWORD_RULES)
    primary = matched[0]

    confidence = min(0.9, 0.5 + len(matched) * 0.05)  # dynamic

    return {
        "categories":       matched,
        "primary_category": primary,
        "confidence":       confidence,
    }

def _apply_override(text_lower: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Rule-based override for Billing/Shipping with Billing priority."""
    billing_kws = _RULE_OVERRIDE_KEYWORDS["Billing"]
    shipping_kws = _RULE_OVERRIDE_KEYWORDS["Shipping"]

    has_billing = any(kw in text_lower for kw in billing_kws)
    has_shipping = any(kw in text_lower for kw in shipping_kws)

    if has_billing:
        result["primary_category"] = "Billing"
        if "Billing" not in result["categories"]:
            result["categories"].insert(0, "Billing")
        result["confidence"] = max(result["confidence"], 0.95)
    elif has_shipping:
        result["primary_category"] = "Shipping"
        if "Shipping" not in result["categories"]:
            result["categories"].insert(0, "Shipping")
        result["confidence"] = max(result["confidence"], 0.95)

    return result

def _parse_json_response(raw: str) -> Dict[str, Any]:
    """
    Safely extract the first JSON object from an LLM text response.
    Handles markdown code fences and surrounding prose.
    """
    # Strip markdown fences if present
    raw = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).strip()

    # Find the first {...} block
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return json.loads(match.group())
    raise ValueError(f"No JSON object found in: {raw[:200]}")

def classify_ticket(text: str, gemini_model=None) -> Dict[str, Any]:
    """
    Classify a ticket into one or more categories.

    Parameters
    ----------
    text         : Ticket text (English preferred).
    gemini_model : Configured GenerativeModel or None (→ keyword fallback).

    Returns
    -------
        "categories": List[str]
        "primary_category": str
        "confidence": float  # 0.0 to 1.0
    """
    text_lower = text.lower()
    # ── LLM path ──────────────────────────────────────────────────────────────
    if gemini_model is not None:
        prompt = CLASSIFICATION_PROMPT.format(ticket_text=text)
        try:
            response = gemini_model.generate_content(prompt)
            parsed = _parse_json_response(response.text)

            # Validate and sanitise
            cats = [c for c in parsed.get("categories", [])
                    if c in VALID_CATEGORIES]
            primary = parsed.get("primary_category", "")
            if primary not in VALID_CATEGORIES:
                primary = cats[0] if cats else "General"
            if not cats:
                cats = [primary]

            result = {
                "categories":       cats,
                "primary_category": primary,
                "confidence":       float(parsed.get("confidence", 0.8)),
            }
            return _apply_override(text_lower, result)

        except Exception as exc:
            logger.warning("LLM classification failed (%s); using keyword fallback.", exc)

    # ── Keyword fallback ──────────────────────────────────────────────────────
    kw_result = _keyword_classify(text)
    return _apply_override(text_lower, kw_result)

