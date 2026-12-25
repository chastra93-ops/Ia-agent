import os
import json
import base64
import logging
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("unified_bot")

# Embedded Gemini API Key
API_KEY = "AQ.Ab8RN6L_ou1-Y2T9jYpC4C0MLPXMgmIw-WGWyMXQ8FXyVE8mVQ"
MODEL_NAME = "gemini-2.5-flash"

# Initialize the Gemini client
client = genai.Client(api_key=API_KEY)

app = FastAPI(
    title="Unified Gemini 2.5 Flash Bot API",
    description="Unified FastAPI bot with intent routing, voice/audio handling, and conversation memory.",
    version="1.0.0",
)

# In-memory conversation history store: {session_id: [types.Content, ...]}
CONVERSATIONS: Dict[str, List[types.Content]] = {}

# Domain-specific system instructions for intent routing
INTENT_INSTRUCTIONS: Dict[str, str] = {
    "restaurant": (
        "You are a friendly, efficient restaurant concierge and reservation assistant. "
        "Help guests with table bookings, menu questions, dietary restrictions, opening hours, "
        "and takeout orders. Confirm party size, date, and time when booking."
    ),
    "hotel": (
        "You are a professional hotel concierge and front-desk assistant. "
        "Assist guests with room reservations, check-in/check-out times, amenities, "
        "room service, local recommendations, and housekeeping requests."
    ),
    "call_center": (
        "You are a calm, empathetic customer support call-center agent. "
        "Listen carefully, troubleshoot issues step by step, log ticket details clearly, "
        "and escalate to a human agent when required."
    ),
    "general": (
        "You are a helpful, concise AI assistant. Answer questions clearly and naturally "
        "in the same language the user uses (including Moroccan Darija, Arabic, French, or English)."
    ),
}

# Keyword maps for fast intent routing
INTENT_KEYWORDS: Dict[str, List[str]] = {
    "restaurant": [
        "table", "reservation", "reserve", "menu", "food", "dinner", "lunch",
        "breakfast", "restaurant", "order", "dish", "vegan", "halal", "delivery",
        "مطعم", "طاولة", "حجز", "أكل", "قائمة", "ماكلة", "عشاء", "غداء",
    ],
    "hotel": [
        "room", "hotel", "suite", "check-in", "check-out", "checkin", "checkout",
        "booking", "stay", "night", "breakfast included", "spa", "pool", "lobby",
        "فندق", "غرفة", "شومبر", "بيوت", "ليلة", "ريزيرفاسيون", "أوطيل",
    ],
    "call_center": [
        "support", "helpdesk", "issue", "problem", "complaint", "refund", "broken",
        "agent", "ticket", "billing", "invoice", "cancel", "error", "bug", "not working",
        "مشكل", "مساعدة", "شكاية", "إلغاء", "فاتورة", "دعم", "سيرفيس",
    ],
}


def detect_intent(text: str, explicit_intent: Optional[str] = None) -> str:
    """Route a message to one of: restaurant, hotel, call_center, general."""
    if explicit_intent:
        normalized = explicit_intent.strip().lower()
        if normalized in INTENT_INSTRUCTIONS:
            return normalized

    lower_text = (text or "").lower()
    scores: Dict[str, int] = {k: 0 for k in INTENT_KEYWORDS}
    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in lower_text:
                scores[intent] += 1

    best_intent = max(scores, key=scores.get)
    if scores[best_intent] > 0:
        return best_intent
    return "general"


def get_system_instruction(intent: str, custom_instruction: Optional[str] = None) -> str:
    """Build the final system instruction combining intent persona and optional overrides."""
    base = INTENT_INSTRUCTIONS.get(intent, INTENT_INSTRUCTIONS["general"])
    if custom_instruction and custom_instruction.strip():
        return f"{base}\n\nAdditional instructions:\n{custom_instruction.strip()}"
    return base


def run_gemini_conversation(
    session_id: str,
    user_text: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    audio_mime_type: str = "audio/ogg",
    explicit_intent: Optional[str] = None,
    custom_system_instruction: Optional[str] = None,
    max_history_turns: int = 12,
) -> Dict[str, Any]:
    """Execute a multi-turn Gemini 2.5 Flash conversation with optional audio input."""
    if not (user_text and user_text.strip()) and not audio_bytes:
        raise ValueError("Either text message or audio input must be provided.")

    intent = detect_intent(user_text or "", explicit_intent)
    system_instruction = get_system_instruction(intent, custom_system_instruction)

    parts: List[types.Part] = []
    if audio_bytes:
        parts.append(types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime_type))
        if not (user_text and user_text.strip()):
            parts.append(
                types.Part.from_text(
                    text="Listen to this voice message, understand the user's request, and respond helpfully in the same language."
                )
            )
    if user_text and user_text.strip():
        parts.append(types.Part.from_text(text=user_text.strip()))

    history = CONVERSATIONS.setdefault(session_id, [])
    history.append(types.Content(role="user", parts=parts))

    # Keep only the most recent turns to control context size
    if len(history) > max_history_turns * 2:
        history = history[-(max_history_turns * 2):]
        CONVERSATIONS[session_id] = history

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.7,
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=history,
        config=config,
    )

    reply_text = response.text or ""
    history.append(
        types.Content(role="model", parts=[types.Part.from_text(text=reply_text)])
    )

    return {
        "session_id": session_id,
        "intent": intent,
        "model": MODEL_NAME,
        "reply": reply_text,
    }


# ---------- Pydantic Models ----------

class ChatRequest(BaseModel):
    message: Optional[str] = Field(default=None, description="Text message from the user.")
    session_id: str = Field(default="default", description="Conversation session identifier.")
    intent: Optional[str] = Field(
        default=None,
        description="Optional explicit intent: restaurant, hotel, call_center, or general.",
    )
    system_instruction: Optional[str] = Field(
        default=None, description="Optional extra system instruction."
    )
    audio_base64: Optional[str] = Field(
        default=None, description="Optional base64-encoded voice/audio payload."
    )
    audio_mime_type: str = Field(
        default="audio/ogg", description="MIME type of audio_base64 (e.g., audio/ogg, audio/mp3, audio/wav)."
    )


class ChatResponse(BaseModel):
    session_id: str
    intent: str
    model: str
    reply: str


# ---------- Endpoints ----------

@app.get("/")
@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "intents": list(INTENT_INSTRUCTIONS.keys()),
        "active_sessions": len(CONVERSATIONS),
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """Unified chat endpoint supporting text, optional base64 voice/audio, and intent routing."""
    audio_bytes: Optional[bytes] = None
    if request.audio_base64:
        try:
            audio_bytes = base64.b64decode(request.audio_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")

    if not (request.message and request.message.strip()) and not audio_bytes:
        raise HTTPException(
            status_code=400, detail="Provide either 'message' or 'audio_base64'."
        )

    try:
        result = run_gemini_conversation(
            session_id=request.session_id,
            user_text=request.message,
            audio_bytes=audio_bytes,
            audio_mime_type=request.audio_mime_type,
            explicit_intent=request.intent,
            custom_system_instruction=request.system_instruction,
        )
        return ChatResponse(**result)
    except Exception as exc:
        logger.exception("Error in /chat")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat/audio", response_model=ChatResponse)
async def chat_audio_upload(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    intent: Optional[str] = Form(None),
    message: Optional[str] = Form(None),
    system_instruction: Optional[str] = Form(None),
):
    """Multipart upload endpoint for direct voice/audio prompt handling."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    mime_type = file.content_type or "audio/ogg"
    try:
        result = run_gemini_conversation(
            session_id=session_id,
            user_text=message,
            audio_bytes=audio_bytes,
            audio_mime_type=mime_type,
            explicit_intent=intent,
            custom_system_instruction=system_instruction,
        )
        return ChatResponse(**result)
    except Exception as exc:
        logger.exception("Error in /chat/audio")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/webhook")
async def webhook_endpoint(request: Request):
    """Flexible webhook endpoint for messaging platforms (text and/or base64 audio)."""
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}")

    session_id = str(
        payload.get("session_id")
        or payload.get("from")
        or payload.get("sender_id")
        or payload.get("user_id")
        or "webhook_default"
    )
    user_text = (
        payload.get("message")
        or payload.get("text")
        or payload.get("body")
        or payload.get("prompt")
    )
    explicit_intent = payload.get("intent")
    custom_instruction = payload.get("system_instruction")

    audio_bytes: Optional[bytes] = None
    audio_mime_type = payload.get("audio_mime_type") or "audio/ogg"
    audio_b64 = payload.get("audio_base64") or payload.get("voice_base64")
    if audio_b64:
        try:
            audio_bytes = base64.b64decode(audio_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}")

    if not (user_text and str(user_text).strip()) and not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Webhook payload must include text ('message'/'text'/'body') or audio ('audio_base64').",
        )

    try:
        result = run_gemini_conversation(
            session_id=session_id,
            user_text=str(user_text) if user_text else None,
            audio_bytes=audio_bytes,
            audio_mime_type=audio_mime_type,
            explicit_intent=explicit_intent,
            custom_system_instruction=custom_instruction,
        )
        return {
            "ok": True,
            "session_id": result["session_id"],
            "intent": result["intent"],
            "model": result["model"],
            "reply": result["reply"],
        }
    except Exception as exc:
        logger.exception("Error in /webhook")
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
