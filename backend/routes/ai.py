import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

from backend.services.llm_service import generate_response

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai", tags=["AI"])

class GenerateRequest(BaseModel):
    prompt: str

class GenerateResponse(BaseModel):
    response: str


@router.post("/generate", response_model=GenerateResponse)
async def generate_endpoint(request: GenerateRequest) -> GenerateResponse:
    """
    Generate AI response for given prompt.
    
    - Primary: Groq LLaMA3-70B
    - Fallback: Gemini
    - Error handling + retries built-in
    """
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    
    logger.info(f"AI generation requested: {len(request.prompt)} chars")
    
    try:
        ai_response = generate_response(
            prompt=request.prompt.strip(),
            max_retries=2,
            timeout=30.0
        )
        logger.info("AI response generated successfully")
        return GenerateResponse(response=ai_response)
        
    except Exception as e:
        logger.error(f"AI generation failed: {e}")
        raise HTTPException(status_code=500, detail="AI service error")

