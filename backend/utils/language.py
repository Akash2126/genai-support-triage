"""
backend/utils/language.py
──────────────────────────
Language detection (English vs Hindi/Hinglish) and internal translation
via Gemini.  Falls back gracefully when the LLM is unavailable.
"""

from __future__ import annotations

import logging
import re
from typing import Tuple

logger = logging.getLogger(__name__)

# ── Common Hindi / Hinglish marker words ─────────────────────────────────────
# These are high-frequency words written in Latin script that are rarely
# found in ordinary English text.

HINGLISH_MARKERS: set[str] = {
    "hai", "hain", "nahi", "karo", "kiya", "mera", "meri", "mere",
    "aap", "apna", "apni", "yeh", "yaar", "bhai", "didi", "bata",
    "kya", "kab", "kaise", "kyun", "par", "aur", "lekin", "sirf",
    "abhi", "bahut", "thoda", "theek", "agar", "toh", "please",
    "matlab", "samajh", "dikkat", "problem", "iska", "uska",
    "mujhe", "tumhe", "tumhara", "hamara", "account", "karo",
}


def detect_language(text: str) -> str:
    """
    Return an ISO language code for the supplied text.
    Priority: exact library detection → Hinglish heuristic → default 'en'.

    Returns
    -------
    'hi'  – Hindi (Devanagari script)
    'hi-en' – Hinglish (Hindi–English code-switching, Latin script)
    'en'  – English (default)
    'xx'  – Other
    """
    # ── Devanagari Unicode block (U+0900 – U+097F) ──────────────────────────
    devanagari_chars = re.findall(r"[\u0900-\u097F]", text)
    if len(devanagari_chars) / max(len(text), 1) > 0.15:
        return "hi"

    # ── Hinglish heuristic ───────────────────────────────────────────────────
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if words:
        hindi_word_count = sum(1 for w in words if w in HINGLISH_MARKERS)
        ratio = hindi_word_count / len(words)
        if ratio > 0.10:
            return "hi-en"

    # ── Try langdetect ───────────────────────────────────────────────────────
    try:
        from langdetect import detect, LangDetectException
        lang = detect(text)
        return lang if lang != "hi" else "hi"
    except Exception:
        pass

    return "en"


def needs_translation(lang: str) -> bool:
    """Return True if the text should be translated to English for LLM use."""
    return lang in ("hi", "hi-en", "ur")


def translate_to_english(text: str, gemini_model=None) -> Tuple[str, bool]:
    """
    Translate *text* to English using Gemini.

    Parameters
    ----------
    text         : Source text (may be Hindi / Hinglish / etc.)
    gemini_model : A configured google.generativeai.GenerativeModel instance
                   (or None → return original text unchanged).

    Returns
    -------
    (translated_text, was_translated)
    """
    if gemini_model is None:
        logger.warning("translate_to_english: Gemini model not available; "
                       "returning original text.")
        return text, False

    prompt = (
        "Translate the following text to English accurately. "
        "If the text is already in English, return it unchanged. "
        "Return ONLY the translated text without any explanation.\n\n"
        f"Text: {text}"
    )
    try:
        response = gemini_model.generate_content(prompt)
        translated = response.text.strip()
        return translated, True
    except Exception as exc:
        logger.error("Translation failed: %s", exc)
        return text, False
