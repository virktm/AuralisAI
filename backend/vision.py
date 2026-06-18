"""Local clinical-image description via Ollama (MedGemma).

Describe, never diagnose: the prompt forces hedged, morphology-only output
and forbids diagnoses/treatment. This is a safety choice (no wrong diagnosis
in a legal record) and a regulatory one (stays clear of MDR diagnostic-device
territory).

Privacy: the image is base64-encoded in memory, sent ONLY to the local
Ollama instance, and never written to disk or logged.

Env:
  OLLAMA_URL          (default http://localhost:11434)
  OLLAMA_VISION_MODEL (default "medgemma")
"""
from __future__ import annotations

import os
import base64
import logging

import httpx

log = logging.getLogger("auralis.vision")

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "medgemma")
TIMEOUT = float(os.environ.get("VISION_TIMEOUT", "120"))

PROMPT_DE = """Du bist ein klinischer Dokumentationsassistent. Beschreibe \
NUR die sichtbare Morphologie dieses klinischen Fotos, in vorsichtiger, \
abgesicherter Sprache ("erscheint", "vereinbar mit dem Aspekt von", \
"vermutlich"). STRENG VERBOTEN: Diagnosen nennen, Therapie empfehlen, \
Ursachen behaupten.

Antworte strukturiert genau in diesem Format:
TYP: (z.B. Hautläsion, Wunde, Schwellung — als Erscheinungsbild, keine Diagnose)
LOKALISATION: (sichtbare Körperregion, falls erkennbar)
MORPHOLOGIE: (Form, Begrenzung, Oberfläche, Anordnung)
FARBE: (Farbton, Verteilung)
GRÖSSE: (geschätzt, nur falls Referenz sichtbar, sonst "nicht bestimmbar")
MERKMALE: (Sekret, Kruste, Schuppung, Umgebungsrötung etc.)
UNSICHERHEITEN: (Bildqualität, verdeckte Bereiche, was NICHT beurteilbar ist)"""

PROMPT_EN = """You are a clinical documentation assistant. Describe ONLY the \
visible morphology of this clinical photo, using hedged language ("appears", \
"consistent with the appearance of", "possibly"). STRICTLY FORBIDDEN: naming \
a diagnosis, recommending treatment, asserting causes.

Answer in exactly this structure:
TYPE: (e.g. skin lesion, wound, swelling — appearance only, not a diagnosis)
LOCATION: (visible body region, if identifiable)
MORPHOLOGY: (shape, borders, surface, arrangement)
COLOUR: (hue, distribution)
SIZE: (estimated only if a reference is visible, else "not determinable")
FEATURES: (discharge, crusting, scaling, surrounding erythema, etc.)
UNCERTAINTIES: (image quality, occluded areas, what canNOT be assessed)"""

_STUB_DE = """TYP: [STUB] Keine lokale Bildanalyse verfügbar
LOKALISATION: nicht bestimmbar
MORPHOLOGIE: nicht bestimmbar
FARBE: nicht bestimmbar
GRÖSSE: nicht bestimmbar
MERKMALE: nicht bestimmbar
UNSICHERHEITEN: Ollama/MedGemma nicht erreichbar — `ollama pull medgemma` \
ausführen und Ollama starten. Das Bild wurde NICHT gespeichert."""


async def describe_image(image_bytes: bytes, mime: str = "image/jpeg",
                         language: str = "de") -> dict:
    """Return {"description": str, "model": str, "stub": bool}.

    The description is a hedged, structured morphology report. The caller
    (frontend) renders it as a candidate card that the physician must
    explicitly confirm before it enters the note.
    """
    prompt = PROMPT_DE if language == "de" else PROMPT_EN
    b64 = base64.b64encode(image_bytes).decode("ascii")

    payload = {
        "model": VISION_MODEL,
        "prompt": prompt,
        "images": [b64],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = (data.get("response") or "").strip()
        if not text:
            raise ValueError("empty model response")
        return {"description": text, "model": VISION_MODEL, "stub": False}
    except Exception as exc:  # noqa: BLE001 — degrade gracefully, never crash
        log.warning("Vision model unavailable (%s) -> stub description",
                    type(exc).__name__)
        return {"description": _STUB_DE, "model": "stub", "stub": True}
