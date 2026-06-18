"""Auralis AI — FastAPI backend.

Endpoints:
  WS   /ws/transcribe       16 kHz mono int16 PCM in -> utterance JSON out
  POST /api/describe-image  clinical photo -> hedged local-VLM description
  POST /api/generate-note   corrected transcript -> grounded ARZTBRIEF
  GET  /                    serves the PWA (frontend/)

Privacy invariants:
  NO database. NO disk writes of patient data. NO logging of patient text.
  Each WebSocket/request handles data in memory and forgets it.
  (Also disable reverse-proxy/uvicorn body logging in production.)
"""
from __future__ import annotations

import os
import json
import struct
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from asr import transcribe_chunk, asr_available, SAMPLE_RATE
from flagger import flag_utterance
from vision import describe_image
from note import generate_note

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("auralis.server")

app = FastAPI(title="Auralis AI", docs_url=None, redoc_url=None)

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

# ---------------------------------------------------------------------------
# Utterance segmentation: simple energy gate. The fine-grained Silero VAD
# runs inside faster-whisper (vad_filter=True); this gate only decides where
# one utterance ends so we can transcribe per-utterance.
# ---------------------------------------------------------------------------
SILENCE_RMS = 350          # int16 RMS below this = silence
# Lower SILENCE_MS_TO_CUT/MAX_UTTER_MS = utterances appear sooner, at the
# cost of cutting more aggressively on short natural pauses. Tune via env.
SILENCE_MS_TO_CUT = int(os.environ.get("SILENCE_MS_TO_CUT", "400"))
MIN_UTTER_MS = 400         # ignore blips shorter than this
MAX_UTTER_MS = int(os.environ.get("MAX_UTTER_MS", "8000"))
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000


def _rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm[:n * 2])
    return (sum(s * s for s in samples) / n) ** 0.5


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket) -> None:
    await ws.accept()
    language = "de"
    buffer = bytearray()
    silence_ms = 0
    utter_id = 0

    await ws.send_json({"type": "ready", "asr": "live" if asr_available()
                        else "stub", "sample_rate": SAMPLE_RATE})

    async def emit(pcm: bytes) -> None:
        nonlocal utter_id
        if len(pcm) < MIN_UTTER_MS * BYTES_PER_MS:
            return
        utter_id += 1
        result = transcribe_chunk(bytes(pcm), language=language)
        text = result["text"].strip()
        if not text:
            return
        flags = flag_utterance(text, words=result["words"])
        await ws.send_json({
            "type": "utterance",
            "id": utter_id,
            "text": text,
            "words": result["words"],
            "flags": [f.to_dict() for f in flags.flags],
            "stub": result.get("stub", False),
        })

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if (data := msg.get("bytes")) is not None:
                buffer.extend(data)
                # analyse in fixed 100 ms windows, NOT per network chunk:
                # a large chunk mixing speech and pause would otherwise
                # average above the threshold and silence would never fire
                # (found by long-conversation dataset testing).
                WIN = BYTES_PER_MS * 100
                for i in range(0, len(data), WIN):
                    win = data[i:i + WIN]
                    win_ms = len(win) // BYTES_PER_MS or 1
                    if _rms(win) < SILENCE_RMS:
                        silence_ms += win_ms
                    else:
                        silence_ms = 0

                cut = silence_ms >= SILENCE_MS_TO_CUT
                too_long = len(buffer) >= MAX_UTTER_MS * BYTES_PER_MS
                if cut or too_long:
                    pcm, buffer = bytes(buffer), bytearray()
                    silence_ms = 0
                    await emit(pcm)

            elif (text := msg.get("text")) is not None:
                try:
                    ctrl = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if ctrl.get("type") == "config":
                    language = ctrl.get("lang", language)
                    await ws.send_json({"type": "config-ack", "lang": language})
                elif ctrl.get("type") == "flush":   # Hold/Stop pressed
                    pcm, buffer = bytes(buffer), bytearray()
                    silence_ms = 0
                    await emit(pcm)
                    await ws.send_json({"type": "flushed"})
    except WebSocketDisconnect:
        pass
    finally:
        buffer.clear()   # patient audio gone with the connection


@app.post("/api/describe-image")
async def api_describe_image(image: UploadFile = File(...),
                             language: str = Form("de")) -> JSONResponse:
    data = await image.read()
    if not data:
        return JSONResponse({"error": "empty image"}, status_code=400)
    result = await describe_image(data, mime=image.content_type or "image/jpeg",
                                  language=language)
    del data                       # held in memory only; never persisted
    return JSONResponse(result)


@app.post("/api/generate-note")
async def api_generate_note(payload: dict) -> JSONResponse:
    transcript = (payload.get("transcript") or "").strip()
    if not transcript:
        return JSONResponse({"error": "empty transcript"}, status_code=400)
    images = payload.get("images") or []
    language = payload.get("language", "de")
    result = await generate_note(transcript, images=images, language=language)
    return JSONResponse(result)     # returned and forgotten — no storage


@app.get("/api/health")
async def api_health() -> JSONResponse:
    """Operator endpoint: which exact models are serving right now.

    Lets you verify version pins after any `ollama pull` (the digest is the
    only immutable identifier — tags are mutable). No patient data involved.
    """
    import os
    import httpx
    from asr import MODEL_NAME, DEVICE, LOCAL_ONLY
    from vision import OLLAMA_URL, VISION_MODEL
    from note import LLM_ENDPOINT, LLM_MODEL

    ollama: dict = {"reachable": False, "models": []}
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            ollama["reachable"] = True
            ollama["models"] = [
                {"name": m.get("name"),
                 "digest": (m.get("digest") or "")[:19],
                 "size_gb": round((m.get("size") or 0) / 1e9, 2)}
                for m in r.json().get("models", [])]
    except Exception:  # noqa: BLE001 — health must never fail
        pass

    return JSONResponse({
        "asr": {"available": asr_available(), "model": MODEL_NAME,
                "device": DEVICE, "local_only_pin": LOCAL_ONLY},
        "vision_model_configured": VISION_MODEL,
        "llm_model_configured": LLM_MODEL,
        "llm_endpoint": LLM_ENDPOINT,
        "ollama": ollama,
    })


# ---------------------------------------------------------------------------
# Static PWA
# ---------------------------------------------------------------------------
@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


@app.get("/sw.js")
async def sw() -> FileResponse:
    return FileResponse(FRONTEND / "sw.js",
                        media_type="application/javascript")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
