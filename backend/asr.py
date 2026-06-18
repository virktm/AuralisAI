"""faster-whisper wrapper for Auralis AI.

Auto-detect wiring: if faster-whisper is installed the real model is used
(lazy-loaded on first utterance); otherwise a clearly marked stub result is
returned so the rest of the pipeline stays testable.

Anti-hallucination settings:
  - vad_filter=True            -> Silero VAD strips silence inside the chunk
  - condition_on_previous_text=False -> no runaway context loops
  - word_timestamps=True       -> per-word confidence for the flagger

Env:
  WHISPER_MODEL    (default "medium")   e.g. large-v3, distil-large-v3, medium
  WHISPER_DEVICE   (default "auto")     cpu | cuda | auto
  WHISPER_COMPUTE  (default "auto")     int8 | float16 | auto
"""
from __future__ import annotations

import os
import io
import wave
import logging

log = logging.getLogger("auralis.asr")

MODEL_NAME = os.environ.get("WHISPER_MODEL", "medium")
DEVICE = os.environ.get("WHISPER_DEVICE", "auto")
COMPUTE = os.environ.get("WHISPER_COMPUTE", "auto")
# Production: set WHISPER_LOCAL_ONLY=1 after the first download. The model
# is then served from the local cache and can never silently change —
# updates become a deliberate operator action (unset, restart, re-pin).
LOCAL_ONLY = os.environ.get("WHISPER_LOCAL_ONLY", "0") == "1"

SAMPLE_RATE = 16000

_model = None
_available: bool | None = None


def asr_available() -> bool:
    global _available
    if _available is None:
        try:
            import faster_whisper  # noqa: F401
            _available = True
        except ImportError:
            _available = False
            log.warning("faster-whisper not installed -> ASR runs in STUB "
                        "mode. `pip install faster-whisper` to enable.")
    return _available


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        log.info("Loading Whisper model '%s' (device=%s compute=%s)…",
                 MODEL_NAME, DEVICE, COMPUTE)
        _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE,
                              local_files_only=LOCAL_ONLY)
    return _model


def pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw mono 16-bit PCM in a WAV container (in memory)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def transcribe_chunk(pcm: bytes, language: str = "de") -> dict:
    """Transcribe one utterance of raw 16 kHz mono int16 PCM.

    Returns {"text": str, "words": [{"word","confidence"}], "stub": bool}
    """
    if not asr_available():
        secs = len(pcm) / 2 / SAMPLE_RATE
        return {
            "text": f"[STUB-Transkript: {secs:.1f}s Audio empfangen — "
                    f"faster-whisper installieren für echte Transkription]",
            "words": [],
            "stub": True,
        }

    model = _get_model()
    wav = io.BytesIO(pcm16_to_wav_bytes(pcm))
    segments, _info = model.transcribe(
        wav,
        language=language,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=True,
        beam_size=5,
    )
    text_parts: list[str] = []
    words: list[dict] = []
    for seg in segments:
        text_parts.append(seg.text.strip())
        for w in (seg.words or []):
            words.append({"word": w.word, "confidence": round(w.probability, 3)})
    return {"text": " ".join(t for t in text_parts if t),
            "words": words,
            "stub": False}
