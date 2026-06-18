"""ARZTBRIEF generation + grounding verifier for Auralis AI.

Two halves:

1. generate_note()  — builds the structured note (SUBJEKTIV / OBJEKTIV /
   BEURTEILUNG / PLAN + Patienteninfo). Auto-detect wiring: uses a local
   Ollama LLM if reachable, otherwise a deterministic rule-based stub so the
   pipeline (and the verifier below) always works.

2. verify_grounding() — THE safety pass for error classes 2 & 3:
   every OBJEKTIV finding and BEURTEILUNG diagnosis must carry a verbatim
   anchor in the corrected transcript (difflib similarity).
     - unanchored finding   -> "Nicht dokumentiert"
     - unanchored diagnosis -> suffix "— UNBELEGT — ärztlich prüfen"
     - negation polarity is taken from the ANCHORED transcript sentence:
       "…schließe ich aus" forces "Ausschluss von …" in the note.

Uses only stdlib (re, difflib) + httpx for the optional LLM call.
Run `python note.py` to execute the grounding self-tests.

Env:
  LLM_ENDPOINT (default http://localhost:11434)  — point at local Ollama;
                a cloud LLM would send the transcript off-machine.
  LLM_MODEL    (default "llama3.1")
"""
from __future__ import annotations

import os
import re
import difflib
import logging

log = logging.getLogger("auralis.note")

LLM_ENDPOINT = os.environ.get("LLM_ENDPOINT", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "180"))

ANCHOR_THRESHOLD = 0.55   # difflib ratio below this = unanchored

NEGATION_RE = re.compile(
    r"\bkein(e|er|em|en|es)?\b|\bnicht\b|\bohne\b|\bausschluss\b|"
    r"\bausgeschlossen\b|\bschließe\b.{0,40}\baus\b|\bschliesse\b.{0,40}\baus\b|"
    r"\bverneint\b|\bno\b|\bnot\b|\bwithout\b|\bdenies\b|\brule[ds]?\s+out\b|"
    r"\bexclude[ds]?\b",
    re.IGNORECASE,
)

SECTION_HEADERS = ("SUBJEKTIV", "OBJEKTIV", "BEURTEILUNG", "PLAN")
SECTION_HEADERS_EN = ("CHIEF COMPLAINT", "HISTORY OF PRESENT ILLNESS",
                      "PAST MEDICAL HISTORY", "OBJECTIVE", "ASSESSMENT", "PLAN")
# sections whose lines must be transcript-anchored (DE + EN equivalents)
VERIFIED_SECTIONS = {"OBJEKTIV", "BEURTEILUNG", "OBJECTIVE", "ASSESSMENT"}
ALL_HEADERS = set(SECTION_HEADERS) | set(SECTION_HEADERS_EN) | {"PATIENTENINFO", "PATIENT INFO"}

NOTE_PROMPT = """Du bist ein medizinischer Dokumentationsassistent. Erstelle \
aus dem folgenden korrigierten Gesprächstranskript einen strukturierten \
ARZTBRIEF mit GENAU diesen Abschnitten:

PATIENTENINFO:
SUBJEKTIV:
OBJEKTIV:
BEURTEILUNG:
PLAN:

Regeln:
- Verwende AUSSCHLIESSLICH Informationen aus dem Transkript. Erfinde nichts.
- Jede Zeile in OBJEKTIV und BEURTEILUNG muss sich wörtlich auf das
  Transkript stützen.
- Übernimm Verneinungen exakt ("schließe ich aus" -> "Ausschluss von …").
- Knappe Stichpunkt-Zeilen, eine Aussage pro Zeile.

TRANSKRIPT:
{transcript}

BESTÄTIGTE BILDBEFUNDE (vom Arzt freigegeben, gehören in OBJEKTIV):
{images}
"""

NOTE_PROMPT_EN = """You are a medical documentation assistant. From the \
following corrected consultation transcript, produce a structured clinical \
note in Markdown with EXACTLY these sections:

PATIENT INFO:
CHIEF COMPLAINT:
HISTORY OF PRESENT ILLNESS:
PAST MEDICAL HISTORY:
OBJECTIVE:
ASSESSMENT:
PLAN:

Rules:
- Use ONLY information from the transcript. Invent nothing.
- Every line under OBJECTIVE and ASSESSMENT must be verbatim-supported by
  the transcript.
- Preserve negations exactly ("we rule out" -> "Ruled out: ...").
- Terse bullet lines, one statement per line.

TRANSCRIPT:
{transcript}

CONFIRMED IMAGE FINDINGS (physician-approved, belong in OBJECTIVE):
{images}
"""


# ---------------------------------------------------------------------------
# Sentence utilities
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _normalize(s: str) -> str:
    return re.sub(r"[^a-zäöüß0-9 ]", " ", s.lower()).strip()


def find_anchor(line: str, sentences: list[str]) -> tuple[str | None, float]:
    """Best-matching transcript sentence for a note line (difflib ratio)."""
    norm_line = _normalize(line)
    best, best_ratio = None, 0.0
    for sent in sentences:
        r = difflib.SequenceMatcher(None, norm_line, _normalize(sent)).ratio()
        # also reward containment of the line's key tokens in the sentence
        tokens = [t for t in norm_line.split() if len(t) > 4]
        if tokens:
            hit = sum(1 for t in tokens if t in _normalize(sent)) / len(tokens)
            r = max(r, hit)
        if r > best_ratio:
            best, best_ratio = sent, r
    return best, best_ratio


# ---------------------------------------------------------------------------
# Grounding verifier (error classes 2 & 3)
# ---------------------------------------------------------------------------
def verify_grounding(note: str, transcript: str, language: str = "de") -> dict:
    """Strip/flag anything in OBJEKTIV/OBJECTIVE/BEURTEILUNG/ASSESSMENT not
    anchored in the transcript. Works for both the German ARZTBRIEF schema
    and the English SOAP-style schema.

    Returns {"note": str, "issues": [str]}.
    """
    de = language == "de"
    sentences = split_sentences(transcript)
    issues: list[str] = []
    out_lines: list[str] = []
    section = None

    for raw in note.splitlines():
        line = raw.rstrip()
        header = line.strip().rstrip(":").upper()
        if header in ALL_HEADERS:
            section = header
            out_lines.append(line)
            continue

        content = line.strip().lstrip("-•* ").strip()
        if not content or section not in VERIFIED_SECTIONS:
            out_lines.append(line)
            continue
        # already-processed or image lines are exempt (images are confirmed
        # by the physician, not present in the spoken transcript)
        if content.lower().startswith(("nicht dokumentiert", "not documented",
                                       "siehe bild", "see image",
                                       "bildbefund", "image finding")):
            out_lines.append(line)
            continue

        anchor, ratio = find_anchor(content, sentences)

        if ratio < ANCHOR_THRESHOLD:
            if section in ("OBJEKTIV", "OBJECTIVE"):
                if de:
                    out_lines.append(f"- Nicht dokumentiert "
                                     f"(entfernt: \"{content}\")")
                    issues.append(f"OBJEKTIV ohne Beleg entfernt: \"{content}\"")
                else:
                    out_lines.append(f"- Not documented "
                                     f"(removed: \"{content}\")")
                    issues.append(f"OBJECTIVE finding removed, no transcript "
                                  f"anchor: \"{content}\"")
            else:
                if de:
                    out_lines.append(f"- {content} — UNBELEGT — ärztlich prüfen")
                    issues.append(f"BEURTEILUNG unbelegt: \"{content}\"")
                else:
                    out_lines.append(f"- {content} — UNSUPPORTED — "
                                     f"physician review required")
                    issues.append(f"ASSESSMENT unsupported: \"{content}\"")
            continue

        # polarity: take negation from the ANCHORED sentence
        anchor_negated = bool(NEGATION_RE.search(anchor or ""))
        line_negated = bool(NEGATION_RE.search(content))
        if anchor_negated and not line_negated:
            if de:
                out_lines.append(f"- Ausschluss von: {content} "
                                 f"(Beleg: \"{anchor}\")")
                issues.append(f"Polarität korrigiert (Negation im "
                              f"Transkript): \"{content}\"")
            else:
                out_lines.append(f"- Ruled out: {content} "
                                 f"(anchor: \"{anchor}\")")
                issues.append(f"Polarity corrected (negated in transcript): "
                              f"\"{content}\"")
            continue

        out_lines.append(f"- {content}" if not line.lstrip().startswith(("-", "•", "*"))
                         else line)

    return {"note": "\n".join(out_lines), "issues": issues}


# ---------------------------------------------------------------------------
# Note generation (LLM with deterministic stub fallback)
# ---------------------------------------------------------------------------
_SUBJ_CUES = ("berichtet", "klagt", "gibt an", "fühlt", "schmerz", "seit",
              "patient sagt", "complains", "reports", "feels")
_OBJ_CUES = ("befund", "untersuchung", "blutdruck", "puls", "temperatur",
             "auskultation", "palpation", "labor", "mmhg", "exam", "vital",
             "blood pressure", "heart rate", "pulse", "temperature",
             "auscultation", "saturation", "lab result")
_ASSESS_CUES = ("verdacht", "diagnose", "ausschluss", "schließe", "schliesse",
                "vereinbar", "beurteilung", "assessment", "rule", "diagnosis",
                "hinweis auf")
_PLAN_CUES = ("therapie", "gabe", "verordn", "empfehl", "kontrolle",
              "wiedervorstellung", "überweisung", "rezept", "plan",
              "follow-up", "prescri", "weiter")


_PMH_CUES = ("history", "diagnosed", "years ago", "chronic", "previous",
             "vorerkrankung", "bekannte", "seit jahren")


def _stub_note(transcript: str, images: list[str], language: str) -> str:
    """Deterministic rule-based note — used when no LLM is reachable.

    Every line is copied verbatim from the transcript (so it is grounded by
    construction); classification into sections is cue-word based.
    DE -> ARZTBRIEF schema, EN -> SOAP-style schema.
    """
    de = language == "de"
    headers = SECTION_HEADERS if de else SECTION_HEADERS_EN
    obj_h = "OBJEKTIV" if de else "OBJECTIVE"
    assess_h = "BEURTEILUNG" if de else "ASSESSMENT"
    subj_h = "SUBJEKTIV" if de else "HISTORY OF PRESENT ILLNESS"
    nd = "Nicht dokumentiert" if de else "Not documented"

    sections: dict[str, list[str]] = {h: [] for h in headers}
    for sent in split_sentences(transcript):
        low = sent.lower()
        if any(c in low for c in _ASSESS_CUES):
            sections[assess_h].append(sent)
        elif any(c in low for c in _PLAN_CUES):
            sections["PLAN"].append(sent)
        elif any(c in low for c in _OBJ_CUES):
            sections[obj_h].append(sent)
        elif not de and any(c in low for c in _PMH_CUES):
            sections["PAST MEDICAL HISTORY"].append(sent)
        else:
            sections[subj_h].append(sent)
    # EN: first subjective sentence doubles as the chief complaint
    if not de and sections[subj_h]:
        sections["CHIEF COMPLAINT"].append(sections[subj_h][0])

    if de:
        lines = ["ARZTBRIEF (Entwurf — [STUB-Generator, kein LLM erreichbar])",
                 "", "PATIENTENINFO:",
                 "- Datum/Patient: durch Behandler:in zu ergänzen", ""]
        img_label = "Bildbefund (ärztlich bestätigt)"
    else:
        lines = ["CLINICAL NOTE (draft — [STUB generator, no LLM reachable])",
                 "", "PATIENT INFO:",
                 "- Date/patient: to be completed by clinician", ""]
        img_label = "Image finding (physician-confirmed)"

    for h in headers:
        lines.append(f"{h}:")
        for s in sections[h]:
            lines.append(f"- {s}")
        if h == obj_h:
            for img in images:
                first = img.strip().splitlines()[0] if img.strip() else ""
                lines.append(f"- {img_label}: {first}")
                for extra in img.strip().splitlines()[1:]:
                    lines.append(f"  {extra}")
        if not sections[h] and not (h == obj_h and images):
            lines.append(f"- {nd}")
        lines.append("")
    return "\n".join(lines)


async def _llm_note(transcript: str, images: list[str],
                    language: str = "de") -> str | None:
    try:
        import httpx
        tmpl = NOTE_PROMPT if language == "de" else NOTE_PROMPT_EN
        prompt = tmpl.format(
            transcript=transcript,
            images="\n---\n".join(images) if images else
                   ("(keine)" if language == "de" else "(none)"))
        async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
            resp = await client.post(
                f"{LLM_ENDPOINT}/api/generate",
                json={"model": LLM_MODEL, "prompt": prompt, "stream": False,
                      "options": {"temperature": 0.1}})
            resp.raise_for_status()
            text = (resp.json().get("response") or "").strip()
            return text or None
    except Exception as exc:  # noqa: BLE001
        log.warning("Note LLM unavailable (%s) -> stub generator",
                    type(exc).__name__)
        return None


async def generate_note(transcript: str, images: list[str] | None = None,
                        language: str = "de") -> dict:
    """Generate + ground-verify the ARZTBRIEF. Stateless: nothing persisted.

    Returns {"note": str, "issues": [str], "stub": bool}.
    """
    images = images or []
    raw = await _llm_note(transcript, images, language)
    stub = raw is None
    if stub:
        raw = _stub_note(transcript, images, language)
    verified = verify_grounding(raw, transcript, language)
    return {"note": verified["note"], "issues": verified["issues"],
            "stub": stub}


# ---------------------------------------------------------------------------
# Grounding self-tests — the example error classes
# ---------------------------------------------------------------------------
def _run_tests() -> None:
    transcript = (
        "Der Patient berichtet über Kopfschmerzen seit drei Tagen. "
        "Der Blutdruck liegt bei 180 zu 110. "
        "Eine intrakranielle Blutung schließe ich aus. "
        "Die Pupillen sind seitengleich."
    )
    note = "\n".join([
        "PATIENTENINFO:",
        "- Datum: heute",
        "SUBJEKTIV:",
        "- Kopfschmerzen seit drei Tagen",
        "OBJEKTIV:",
        "- Blutdruck 180 zu 110",
        "- Pupillen seitengleich",
        "- Herzgeräusch Grad 3 auskultiert",          # NOT in transcript
        "BEURTEILUNG:",
        "- intrakranielle Blutung",                    # transcript NEGATES it
        "- Verdacht auf Diabetes mellitus",            # NOT in transcript
        "PLAN:",
        "- Kontrolle morgen",
    ])
    res = verify_grounding(note, transcript)
    out = res["note"]

    checks = [
        ("unanchored OBJEKTIV finding -> Nicht dokumentiert",
         "Nicht dokumentiert" in out and "Herzgeräusch" in out
         and "- Herzgeräusch Grad 3 auskultiert" not in out.splitlines()),
        ("unanchored diagnosis -> UNBELEGT flag",
         "Diabetes mellitus — UNBELEGT — ärztlich prüfen" in out),
        ("negated anchor -> Ausschluss von …",
         "Ausschluss von: intrakranielle Blutung" in out),
        ("grounded finding kept verbatim",
         "- Blutdruck 180 zu 110" in out),
        ("grounded finding 2 kept",
         "- Pupillen seitengleich" in out),
        ("issues reported",
         len(res["issues"]) == 3),
    ]
    # English SOAP schema grounding
    transcript_en = ("The patient reports chest pain since yesterday. "
                     "Blood pressure is 140 over 90. "
                     "We rule out pneumonia.")
    note_en = "\n".join([
        "CHIEF COMPLAINT:", "- chest pain",
        "OBJECTIVE:",
        "- Blood pressure 140 over 90",
        "- Lungs clear on auscultation",        # NOT in transcript
        "ASSESSMENT:",
        "- pneumonia",                           # transcript NEGATES it
        "PLAN:", "- follow-up next week",
    ])
    res_en = verify_grounding(note_en, transcript_en, language="en")
    out_en = res_en["note"]
    checks += [
        ("EN: unanchored OBJECTIVE -> Not documented",
         "Not documented" in out_en and "Lungs clear" in out_en),
        ("EN: negated anchor -> Ruled out",
         "Ruled out: pneumonia" in out_en),
        ("EN: grounded finding kept",
         "- Blood pressure 140 over 90" in out_en),
    ]

    failures = 0
    for label, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        failures += 0 if ok else 1
    if failures:
        print("\n--- verified note (DE) ---\n" + out)
        print("\n--- verified note (EN) ---\n" + out_en)
    print(f"\n{('ALL GROUNDING TESTS PASSED' if failures == 0 else f'{failures} FAILURES')}")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    _run_tests()
