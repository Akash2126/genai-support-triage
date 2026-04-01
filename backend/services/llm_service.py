import logging
import os
import time
from typing import Optional

from groq import Groq, GroqError
import google.generativeai as genai

from backend.config import GROQ_API_KEY, GROQ_MODEL, GEMINI_API_KEY, GEMINI_MODEL

logger = logging.getLogger(__name__)

# Lazy Gemini singleton (reuse existing pattern)
_gemini_model = None


def _get_gemini() -> Optional[genai.GenerativeModel]:
    global _gemini_model
    if _gemini_model is not None:
        return _gemini_model
    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY missing - Gemini fallback unavailable")
        return None
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel(GEMINI_MODEL)
        logger.info(f"Gemini model '{GEMINI_MODEL}' loaded for fallback")
        return _gemini_model
    except Exception as e:
        logger.error(f"Gemini init failed: {e}")
        return None


def generate_response(
    prompt: str,
    max_retries: int = 2,
    timeout: float = 30.0,
    model: str = "llama3-70b-8192"
) -> str:
    """
    Generate response from Groq LLaMA (primary) with Gemini fallback.
    
    Args:
        prompt: User input prompt
        max_retries: Retry attempts on transient errors
        timeout: Request timeout in seconds
        model: Groq model name
    
    Returns:
        Clean text response
        
    Raises:
        ValueError: All attempts failed
    """
    
    # Primary: Groq
    if GROQ_API_KEY:
        client = Groq(api_key=GROQ_API_KEY)
        
        for attempt in range(max_retries + 1):
            try:
                chat_complete = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=2048,
                    timeout=timeout,
                )
                response = chat_complete.choices[0].message.content.strip()
                logger.info(f"Groq success (attempt {attempt+1}): {len(response)} chars")
                return response
                
            except GroqError as e:
                logger.warning(f"Groq attempt {attempt+1}/{max_retries+1} failed: {e}")
                if attempt == max_retries:
                    break
                time.sleep(2 ** attempt)  # Exponential backoff
            except Exception as e:
                logger.error(f"Groq unexpected error: {e}")
                break
        logger.warning("Groq exhausted retries, trying Gemini fallback")
    
    # Fallback: Gemini
    gemini = _get_gemini()
    if gemini:
        try:
            response = gemini.generate_content(prompt)
            result = response.text.strip()
            logger.info("Gemini fallback success")
            return result
        except Exception as e:
            logger.error(f"Gemini fallback failed: {e}")
    
    # Final error
    error_msg = "AI service temporarily unavailable. Please try again later."
    logger.error(error_msg)
    return error_msg

