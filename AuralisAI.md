# Auralis AI — Live Clinical Scribe (Scaffold)

Bilingual (DE/EN) live medical transcription PWA with safety flagging.
Runs on phone + laptop via browser; all ML runs locally on your laptop.

## Quick start

```bash
cd backend
./run.sh     # creates venv, installs deps, checks Ollama + models, starts the server
```

`run.sh` is the single entry point: it creates `backend/venv`, installs
everything in `requirements.txt` (including faster-whisper), checks whether
Ollama and its models (`medgemma` for image description, `llama3.2:3b` for
note generation) are already present — skipping anything already
installed/pulled — and then starts `uvicorn server:app --host 0.0.0.0 --port
8000`. If Ollama isn't found, it offers to install it via Homebrew; if you
skip that, vision/note generation run in `[STUB]` mode while ASR and the
safety flagger work regardless.

Open http://localhost:8000 on your laptop, or http://<laptop-ip>:8000 on your
phone (same Wi-Fi).

**Day-to-day:** just run `./run.sh` again — every step (venv, deps, model
pulls) skips itself if already done, so re-running costs nothing extra.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | Vanilla JS PWA (single `index.html`), Web Audio API, WebSocket, MediaRecorder/`getUserMedia` | No build step; installable on phone + laptop; one file to audit. Manifest + service worker make it "Add to Home Screen"-able. |
| Transport | WebSocket (audio stream) + REST (`POST` for image & note) | Live audio needs a persistent channel; one-shot calls suit images/notes. |
| Backend | Python 3.12, FastAPI, uvicorn | Async, native WebSocket support, minimal boilerplate. |
| Speech-to-text | faster-whisper (Whisper large-v3 / distil / medium), Silero VAD | Strong German; runs locally (GDPR). VAD strips silence → kills hallucinations. |
| Clinical vision | MedGemma 4B via Ollama (local) | Medical VLM, dermatology-trained. Local-only → patient images never leave the machine. |
| Note LLM | `llama3.2:3b` via local Ollama (default, `LLM_MODEL`) | Generates the ARZTBRIEF. Local keeps transcript on-machine. |
| Safety logic | Rule-based flagger (regex) + grounding verifier (`difflib`) | Auditable, deterministic, no model needed for the critical safety net. |
| Drug/diagnosis normalization (planned) | GERNERMED++ (spaCy), rapidfuzz, BfArM ICD-10-GM tables | German-specific entity extraction + fuzzy matching of garbled ASR terms. |

Hard dependencies are intentionally few: FastAPI, uvicorn, faster-whisper,
httpx, python-multipart. The flagger and grounding verifier use only the
Python standard library, so the safety net has zero model/network reliance.

## Models used

Not one model — three slots, and the safety-critical parts deliberately use none.

| Stage | Model | Where configured |
|---|---|---|
| Speech-to-text | faster-whisper, default `medium` (override: `WHISPER_MODEL=large-v3`, `WHISPER_DEVICE=cuda`, `WHISPER_COMPUTE=float16`) | `backend/asr.py` |
| Image description | MedGemma 4B via local Ollama (`OLLAMA_VISION_MODEL=medgemma`) | `backend/vision.py` |
| ARZTBRIEF generation | Llama 3.2 3B via local Ollama — pluggable default (`LLM_MODEL=llama3.2:3b`, `LLM_ENDPOINT=http://localhost:11434`), set by `run.sh` | `backend/note.py` |
| Safety flagger + grounding verifier | **No model** — regex + difflib, stdlib only | `backend/flagger.py`, `backend/note.py` |

Each slot auto-detects: if the model isn't installed/running, that stage
returns clearly marked `[STUB]` output instead of failing. The header badge
in the PWA shows whether ASR is live or stubbed. MedGemma is the only model
fixed by design intent (medical VLM, describe-not-diagnose); the note LLM is
any Ollama model you point `LLM_MODEL` at.

Licensing: faster-whisper and its weights are MIT (GPU mode pulls in
proprietary NVIDIA CUDA/cuDNN). MedGemma ships under Google's Health AI
Developer Foundations terms and Llama 3.1 under Meta's community license —
free for personal use, but read those two before distributing commercially.

## Model updates after shipping (operator runbook)

The app NEVER updates models on its own — by design. Ollama only changes a
model on an explicit `ollama pull`; faster-whisper serves from local cache
after the first download. A clinical scribe whose model can change overnight
is a validation problem: same audio, different note, no audit trail.

Rules:
1. **Pin what's serving.** Ollama tags (even `llama3.1:8b-instruct-q4_K_M`)
   are mutable; the sha256 digest is the only immutable identifier. Verify
   what is actually running via `GET /api/health` (returns model names +
   digests). For Whisper, set `WHISPER_LOCAL_ONLY=1` after the first
   download — the weights then cannot change without operator action.
2. **Update deliberately, never silently.** No scheduled night-pulls. The
   update procedure is: pull the new tag on a test machine -> run the eval
   suite (`python flagger.py`, `python note.py`, `python test_batch.py
   <known-audio> --lang de` and compare reports) -> only then pull on the
   clinic machine, off-hours (a 5 GB pull will throttle clinic Wi-Fi) ->
   record the new digest from /api/health.
3. **Rollback path.** Keep the previous model tag installed until the new
   one has survived a week of real use: `ollama pull` of the old digest
   restores the exact prior behaviour. Fallbacks for total model failure
   already exist (marked [STUB] output keeps the UI alive), but a stub is
   an outage signal, not an acceptable state mid-consultation.

## Packaging as a desktop app (.app / .exe) — not yet built, planning notes

A clinic should ideally be able to double-click one icon — no terminal, no
`setup.sh`, no manually installing Python or Ollama. This is **possible but
not trivial**, and hasn't been built yet. These are the notes for doing it.

### Why it's not a literal single-file .exe
The full stack is large and has a moving part that isn't pure Python:

- Python deps + faster-whisper runtime: ~360 MB
- faster-whisper `medium` model weights: ~1.5 GB
- Ollama + `llama3.2:3b`: ~2 GB

Total ~3.7 GB. And Ollama runs as its own local server process, not a
Python library — so the package is really **"bundle + launcher"**: a
PyInstaller-built backend, a copy of the Ollama binary, pre-downloaded model
files, and a small launcher that wires them together and opens a browser.

### Bundling mechanism (already supported by the code, no changes needed)
- `backend/asr.py` passes `WHISPER_MODEL` straight into `WhisperModel(...)`.
  faster-whisper accepts a **local directory path** here — pointing it at
  the already-downloaded CTranslate2 snapshot
  (`~/.cache/huggingface/hub/models--Systran--faster-whisper-medium/snapshots/<hash>`)
  makes it load with zero network calls.
- `backend/note.py` / `vision.py` read `LLM_ENDPOINT` / `LLM_MODEL`
  (`run.sh` already sets `LLM_MODEL=llama3.2:3b`). Ollama just needs to be
  running with `OLLAMA_MODELS` pointed at a bundled copy of
  `~/.ollama/models` containing `llama3.2:3b`.
- `backend/server.py` serves `frontend/` via a path relative to itself, so
  it ships unchanged alongside the backend.

### Recommended build approach
1. Write a small `launcher.py` that:
   - sets `WHISPER_MODEL` to the bundled local Whisper snapshot path,
     `OLLAMA_MODELS` to the bundled models dir, `LLM_MODEL=llama3.2:3b`
   - starts `ollama serve` as a subprocess (bundled `ollama` binary) if
     `localhost:11434` isn't already responding
   - starts `uvicorn` in-process serving `server:app`
   - opens `http://localhost:8000` in the default browser
2. Use **PyInstaller** (`--onedir`, not `--onefile` — a 3.7 GB single-file
   exe is impractical to start) to bundle `launcher.py` + `backend/*.py` +
   `frontend/` + the local Whisper snapshot + the bundled Ollama models dir
   + the platform's `ollama` binary.

### Platform notes
- **macOS**: wrap the PyInstaller output in an `Auralis.app` bundle
  (`Info.plist` + icon from `frontend/icon-512.png`), optionally a `.dmg`
  for distribution. Can be built and tested directly on a Mac.
- **Windows**: PyInstaller doesn't cross-compile — the `.exe` must be built
  *on Windows* (or a `windows-latest` GitHub Actions runner), using a
  Windows `ollama.exe`. Wrap the PyInstaller output with **Inno Setup** into
  a single `AuralisSetup.exe` installer with a Start Menu shortcut.

### Caveats
- The resulting package is ~1-1.5 GB compressed (~3.7 GB unpacked) — too
  large to email; needs a USB drive or file-share link for clinic delivery.
- The bundled `llama3.2:3b` and Whisper `medium` weights are frozen at build
  time — consistent with the "pin what's serving, update deliberately"
  rule above. Updating models later means re-running the packaging process.

## Architecture

```
                          ┌─────────────────────────────────────────┐
   PHONE / LAPTOP         │              LOCAL LAPTOP                 │
  ┌──────────────┐        │   ┌───────────────────────────────────┐  │
  │  PWA (browser)│       │   │         FastAPI (server.py)       │  │
  │              │        │   │                                   │  │
  │ mic ─ getUser │  PCM  │   │  /ws/transcribe ─┐                │  │
  │ Media ───────┼───WS───┼──▶│   VAD segment    │                │  │
  │              │        │   │        │         ▼                │  │
  │ DE/EN toggle │        │   │        │   ┌──────────────┐        │  │
  │ Start/Hold/  │◀──WS───┼───┤  flag  │   │ asr.py       │        │  │
  │ Stop         │ utter- │   │  ◀─────┼───│ faster-whisper│       │  │
  │              │ ance + │   │ flagger│   │ +VAD +wordconf│       │  │
  │ editable     │ flags  │   │  .py   │   └──────────────┘        │  │
  │ transcript   │        │   │                                   │  │
  │  (review     │        │   │  /api/describe-image              │  │
  │   gate)      │  JPEG  │   │        │     ┌──────────────┐      │  │
  │ 📷 photo ────┼──POST──┼──▶│  vision.py──▶│ Ollama:       │      │  │
  │              │◀───────┼───┤  (hedged)    │ MedGemma 4B  │      │  │
  │ candidate    │  JSON  │   │              └──────────────┘      │  │
  │  card        │        │   │                                   │  │
  │ (confirm)    │        │   │  /api/generate-note               │  │
  │              │ corrected│ │        │     ┌──────────────┐      │  │
  │ Generate ────┼──POST──┼──▶│  note.py ───▶│ Ollama: LLM  │      │  │
  │  note        │ transcript│ │   grounding  └──────────────┘      │  │
  │              │◀───────┼───┤   verify pass                      │  │
  │ ARZTBRIEF    │  note  │   │   (difflib anchor check)          │  │
  │ Copy/Download│        │   └───────────────────────────────────┘  │
  └──────┬───────┘        │   NO DB · NO DISK · NO PATIENT-TEXT LOGS  │
         │                └─────────────────────────────────────────┘
         ▼
  Physician pastes note into THEIR patient database (Auralis stores nothing)
```

### Pipeline stages
1. **Capture** — browser streams raw 16 kHz PCM over WebSocket.
2. **Segment** — server splits on silence (VAD) into utterances.
3. **Transcribe** — faster-whisper per utterance, with word-confidence and the
   anti-hallucination settings (`vad_filter`, `condition_on_previous_text=False`).
4. **Flag** — rule-based flagger marks critical pairs, negation cues, low
   confidence. Pushed to the UI live.
5. **Review gate** — clean transcript → straight through; flagged terms → the
   doctor edits + marks reviewed before the summary unlocks.
6. **Image (optional)** — photo → local MedGemma → hedged description →
   physician confirms before it enters OBJEKTIV.
7. **Summarize** — corrected transcript + confirmed images → LLM → ARZTBRIEF,
   then a grounding pass strips/flags anything not anchored in the transcript.
8. **Export** — physician copies/downloads; nothing is stored server-side.

### File map
| File | Lines | Role |
|---|---|---|
| `frontend/index.html` | ~410 | Entire PWA: UI, audio capture, review gate, image card, note export |
| `frontend/manifest.json`, `sw.js` | — | PWA install + offline shell |
| `backend/server.py` | ~170 | FastAPI: WebSocket + 2 REST endpoints |
| `backend/asr.py` | ~85 | faster-whisper wrapper |
| `backend/flagger.py` | ~140 | Rule-based safety flagger (tested) |
| `backend/vision.py` | ~120 | Local MedGemma image description |
| `backend/note.py` | ~190 | ARZTBRIEF generation + grounding verifier (tested) |

## What works in this scaffold
- **PWA frontend**: device mic, DE/EN toggle, Start / Hold / Stop, live
  utterance-by-utterance transcript, colour-flagged critical terms,
  installable (Add to Home Screen).
- **Flagger (fully implemented + tested)**: catches phonetic critical pairs
  (Hypotonie/Hypertonie, Dysphagie/Dysphasie, inter-/intra-…) and
  negation/assertion cues. Run `python flagger.py` to see it pass all
  your example error cases.
- **ASR module**: faster-whisper wrapper with VAD + word-confidence,
  ready to plug in.
- **Vision (clinical photos)**: 📷 button → device camera (rear cam on mobile)
  or file picker → LOCAL MedGemma via Ollama → structured, hedged
  description (type / location / morphology / colour / size / features /
  uncertainties). Renders as a candidate card the physician must **confirm**
  before it enters the OBJEKTIV section. Describe-not-diagnose by design.
- **Server**: WebSocket streaming + silence-based utterance segmentation,
  plus `POST /api/describe-image` and `POST /api/generate-note`.

## Review gate (physician corrects before summary)
The live transcript renders as **editable blocks**. Flagged utterances are
coloured (amber = check, red = critical) and the doctor:
1. edits the text freely (e.g. corrects a misheard Hypotonie → Hypertonie),
2. taps **Mark reviewed** on each flagged block.

**Generate note stays locked until every flagged block is reviewed** — the
button shows "Resolve N flagged terms to continue". Editing alone does not
clear a flag; the doctor must explicitly confirm review. The summary is built
from the *corrected* text, never the raw ASR output.

## Note generation (stateless)
After Stop, "Generate note for patient record" produces the structured
ARZTBRIEF (SUBJEKTIV / OBJEKTIV / BEURTEILUNG / PLAN + Patienteninfo) and
shows Copy / Download buttons. The physician pastes or saves it into THEIR
patient database.

**Storage: none.** No DB, no disk write, no caching of patient text. The
transcript lives in the browser; the note is generated, returned, and
forgotten. Download is a client-side blob — it doesn't touch our server.
- The note generator (`note.py`) IS the grounding/verification pass for error
  classes 2 & 3: every OBJEKTIV finding and diagnosis must carry a verbatim
  transcript anchor. Unanchored findings -> "Nicht dokumentiert"; unanchored
  diagnoses -> flagged "UNBELEGT — ärztlich prüfen". Negation polarity is
  taken from the anchored sentence, so "schließe ich aus" stays "Ausschluss
  von". Tested against your example errors — run the grounding test in note.py.
- LLM call is stubbed; wire `generate_note()` to your model. **For full
  privacy, point `LLM_ENDPOINT` at a local Ollama model** — a cloud LLM means
  the transcript leaves the machine, contradicting the local stance.

### What "stores nothing" actually requires (verify this yourself)
The app code is stateless, but your hosting can still leak:
- uvicorn/FastAPI access logs and reverse-proxy logs may capture request
  bodies → disable body logging.
- your cloud provider's request logging → check and disable.
- browser history/cache → the PWA shell is cached, patient text is not.

## Vision setup (local, privacy-preserving)
```bash
# install Ollama, then:
ollama pull medgemma            # medical VLM, dermatology-trained, 4B
# the server talks to it at http://localhost:11434 by default
```
Patient images are GDPR Art. 9 special-category data — they go ONLY to the
local model. The endpoint holds the image in memory and does not persist it;
retention is your deliberate decision to document, not a silent default.

**Describe vs diagnose:** the model is prompted to report only visible
morphology with hedged language and to never name a diagnosis or recommend
treatment. This is both a safety choice (wrong diagnosis in a legal record)
and a regulatory one (keeps it clear of MDR diagnostic-device territory).
[Likely] MedGemma's dermatology bias means it's better at skin-surface
appearance than trauma-wound depth — treat trauma descriptions with extra
skepticism.

## Run
```bash
cd backend
pip install -r requirements.txt          # adds faster-whisper
# enable real transcription:
#   in server.py uncomment `from asr import transcribe_chunk`
#   and the wav/transcribe lines in ws_transcribe()
uvicorn server:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000 on the laptop, or http://<laptop-ip>:8000 on your
phone (same network). Mic + service worker need HTTPS on real deployments —
use a reverse proxy with TLS, or a tunnel for testing on phone.

Model size via env: `WHISPER_MODEL=large-v3 WHISPER_DEVICE=cuda
WHISPER_COMPUTE=float16 uvicorn ...`

## Implemented since the original scaffold
- Auto-detect model wiring (real faster-whisper/Ollama if present, marked
  `[STUB]` output if not) instead of commented-out code.
- Two-tab UI (Transcript / Note), buttons renamed Start/End consultation.
- **Auto-advance implemented:** End consultation with zero flags ->
  note generates automatically and the Note tab opens. Flags present ->
  review gate blocks until each is confirmed, then manual generate.
- **Bilingual note schema:** DE -> ARZTBRIEF (SUBJEKTIV/OBJEKTIV/BEURTEILUNG/
  PLAN), EN -> SOAP-style (Chief Complaint/HPI/Past Medical History/Objective/
  Assessment/Plan). Grounding verifier handles both.
- Microphone check button (live level meter + verdict).
- Test tooling: `test_client.py` (stream a WAV as live mic audio),
  `test_batch.py` (folder -> markdown/CSV report), `make_test_audio.sh`
  (synthetic DE/EN clips via macOS TTS), `run_kaggle_test.sh`.
- Flagger `PREFIX_ALLOWLIST` (dataset testing exposed "intervals" as a false
  critical). See TestReport.html.

## Still TODO (deliberately not built yet)
- Wire a faster check of the stubbed model calls on first run (models
  auto-detect at runtime; weights still need manual install).
- Speaker diarization (doctor vs patient): NOT implemented — the note sorts
  by content cues, not by voice. See options: pyannote/whisperX or
  per-utterance ECAPA embeddings + 2-means clustering.
- GERNERMED++ entity extraction + rapidfuzz drug normalization + ICD-10-GM lookup.
- AudioWorklet (replace deprecated ScriptProcessor).
- Chrome extension (thin client against the same backend).
- Real PWA icons; HTTPS/TLS for production mic + service-worker access.

## Known limits (read before trusting it)
- Whisper is chunked, not true streaming: text appears per-utterance (~1-2s).
- A clean (unflagged) transcript is NOT proven correct — the flagger is a
  narrow net (critical pairs, negation, low confidence). It won't catch a
  misheard dose or number. The summary review is the backstop for those.
- The flagger is intentionally noisy on negation cues — the grounding pass
  resolves polarity. Better a visible flag than a silent wrong assertion.
- Not a medical device. Real patient use raises MDR + GDPR obligations
  that are out of scope here.
