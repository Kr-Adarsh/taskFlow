"""Speech input/output only: never starts an agent or writes workspace state."""
import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from backend.app.voice import stt, tts

router = APIRouter(prefix="/api/voice", tags=["voice"])
AUDIO_TYPES = {"audio/webm", "video/webm", "audio/ogg", "audio/mp4", "audio/wav", "audio/x-wav"}


@router.get("/status")
def status():
    return {"available": stt.available(), "tts_available": tts.available(), "max_duration_seconds": stt.MAX_AUDIO_SECONDS,
            "max_upload_bytes": stt.MAX_UPLOAD_BYTES}


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=tts.MAX_TEXT_CHARS)


@router.post("/speak")
async def speak(payload: SpeechRequest):
    try:
        audio = await run_in_threadpool(tts.synthesize, payload.text)
    except tts.SpeechError as error:
        raise HTTPException(error.status, error.detail) from error
    return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.post("/transcribe")
async def transcribe(request: Request):
    if not stt.available():
        raise HTTPException(503, "Voice input is unavailable on this server. You can still type.")
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in AUDIO_TYPES:
        raise HTTPException(415, "Use a WebM, Ogg, MP4 or WAV audio recording.")
    payload = bytearray()
    try:
        async with asyncio.timeout(30):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > stt.MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "The recording is too large. Please record a shorter instruction.")
                payload.extend(chunk)
    except TimeoutError as error:
        raise HTTPException(408, "The recording upload timed out. Please try again.") from error
    except ClientDisconnect as error:
        raise HTTPException(400, "The recording upload was interrupted.") from error
    if not payload:
        raise HTTPException(422, "The recording is empty. Please record again.")
    try:
        result = await run_in_threadpool(stt.transcribe, bytes(payload))
    except stt.SpeechError as error:
        raise HTTPException(error.status, error.detail) from error
    return {"ok": True, **result}
