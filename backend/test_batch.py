"""Batch-test Auralis against a folder of audio clips (e.g. a Kaggle dataset).

Streams every WAV/MP3/M4A/FLAC in a folder through /ws/transcribe exactly
like live mic audio, collects utterances + safety flags, and writes a
markdown report + CSV summary.

Non-WAV files are converted via ffmpeg or macOS afconvert (auto-detected).

Usage:
    python test_batch.py path/to/audio_folder [--lang de] [--limit 20]
                         [--url ws://localhost:8000/ws/transcribe]
                         [--report report.md]

Typical Kaggle flow (on your machine):
    pip install kaggle
    # API token: kaggle.com -> Settings -> Create New Token -> ~/.kaggle/kaggle.json
    kaggle datasets download macgence/german-medical-speech-dataset -p ./kaggle_data --unzip
    python test_batch.py ./kaggle_data --lang de --limit 20
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from test_client import load_wav_as_16k_mono

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aiff", ".aif"}


def to_wav(path: Path, tmpdir: str) -> Path | None:
    """Return a WAV path for any audio file (convert if needed)."""
    if path.suffix.lower() == ".wav":
        return path
    out = Path(tmpdir) / (path.stem + ".wav")
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
               "-ar", "16000", "-ac", "1", str(out)]
    elif shutil.which("afconvert"):  # macOS built-in
        cmd = ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
               str(path), str(out)]
    else:
        print(f"  SKIP {path.name}: no ffmpeg/afconvert for conversion")
        return None
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return out
    except subprocess.CalledProcessError as e:
        print(f"  SKIP {path.name}: conversion failed ({e})")
        return None


async def stream_file(ws_url: str, wav: Path, lang: str) -> list[dict]:
    import websockets
    pcm = load_wav_as_16k_mono(str(wav))
    utterances: list[dict] = []
    async with websockets.connect(ws_url, max_size=None) as ws:
        await ws.recv()                                   # ready
        await ws.send(json.dumps({"type": "config", "lang": lang}))
        await ws.recv()                                   # config-ack
        chunk = 16000 * 2 // 4
        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i:i + chunk])
        await ws.send(b"\x00" * 16000)                    # trailing silence
        await ws.send(json.dumps({"type": "flush"}))
        while True:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
            except asyncio.TimeoutError:
                break
            if msg.get("type") == "utterance":
                utterances.append(msg)
            elif msg.get("type") == "flushed":
                break
    return utterances


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--lang", default="de", choices=["de", "en"])
    ap.add_argument("--url", default="ws://localhost:8000/ws/transcribe")
    ap.add_argument("--limit", type=int, default=0, help="max files (0=all)")
    ap.add_argument("--report", default="batch_report.md")
    a = ap.parse_args()

    files = sorted(p for p in Path(a.folder).rglob("*")
                   if p.suffix.lower() in AUDIO_EXT)
    if a.limit:
        files = files[:a.limit]
    if not files:
        sys.exit(f"no audio files found under {a.folder}")
    print(f"{len(files)} file(s) to test -> {a.url}\n")

    rows: list[dict] = []
    md = ["# Auralis batch test report", "",
          f"- folder: `{a.folder}`  lang: `{a.lang}`  files: {len(files)}", ""]

    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(files, 1):
            wav = to_wav(f, tmp)
            if wav is None:
                continue
            print(f"[{i}/{len(files)}] {f.name}")
            try:
                utts = await stream_file(a.url, wav, a.lang)
            except Exception as e:  # noqa: BLE001
                print(f"  ERROR: {e}")
                rows.append({"file": f.name, "utterances": 0,
                             "critical": 0, "check": 0, "error": str(e)})
                continue
            n_crit = sum(1 for u in utts for fl in u["flags"]
                         if fl["type"] == "critical")
            n_chk = sum(1 for u in utts for fl in u["flags"]
                        if fl["type"] == "check")
            text = " ".join(u["text"] for u in utts)
            print(f"  {len(utts)} utterance(s), {n_crit} critical, "
                  f"{n_chk} check\n  {text[:120]}")
            rows.append({"file": f.name, "utterances": len(utts),
                         "critical": n_crit, "check": n_chk, "error": ""})
            md += [f"## {f.name}", ""]
            for u in utts:
                md.append(f"- `#{u['id']}` {u['text']}")
                for fl in u["flags"]:
                    md.append(f"    - **{fl['type']}**: `{fl['term']}` — "
                              f"{fl['reason']}")
            md.append("")

    Path(a.report).write_text("\n".join(md), encoding="utf-8")
    csv_path = Path(a.report).with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "utterances", "critical",
                                           "check", "error"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nreport: {a.report}   summary: {csv_path}")


if __name__ == "__main__":
    asyncio.run(main())
