"""Stream a WAV file into Auralis as if it were live microphone audio.

Lets you test the full pipeline (segmentation -> ASR -> flagger) without
speaking. Sends the file in real-time-sized chunks to /ws/transcribe and
prints every utterance + its safety flags.

Usage:
    python test_client.py path/to/clip.wav [--lang de] [--url ws://localhost:8000/ws/transcribe] [--fast]

    --fast  : send without real-time pacing (quicker, still works)

The WAV is converted to 16 kHz mono int16 automatically (stdlib only).
Requires: pip install websockets
"""
from __future__ import annotations

import argparse
import asyncio
import audioop
import json
import sys
import wave


def load_wav_as_16k_mono(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        frames = audioop.lin2lin(frames, width, 2)
    if ch == 2:
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    if rate != 16000:
        frames, _ = audioop.ratecv(frames, 2, 1, rate, 16000, None)
    return frames


async def run(path: str, lang: str, url: str, fast: bool) -> None:
    try:
        import websockets
    except ImportError:
        sys.exit("pip install websockets")

    pcm = load_wav_as_16k_mono(path)
    secs = len(pcm) / 2 / 16000
    print(f"Streaming {path} ({secs:.1f}s, 16 kHz mono) -> {url}  lang={lang}")

    async with websockets.connect(url, max_size=None) as ws:
        print("server:", await ws.recv())
        await ws.send(json.dumps({"type": "config", "lang": lang}))
        await ws.recv()  # config-ack

        chunk = 16000 * 2 // 4            # 250 ms per packet
        for i in range(0, len(pcm), chunk):
            await ws.send(pcm[i:i + chunk])
            if not fast:
                await asyncio.sleep(0.25)  # real-time pacing

        # trailing silence so the energy gate closes the last utterance,
        # then an explicit flush as backstop
        await ws.send(b"\x00" * 16000)
        await ws.send(json.dumps({"type": "flush"}))

        while True:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            except asyncio.TimeoutError:
                break
            if msg.get("type") == "utterance":
                print(f"\n#{msg['id']}  {msg['text']}")
                for f in msg.get("flags", []):
                    mark = "CRITICAL" if f["type"] == "critical" else "check"
                    print(f"    [{mark}] '{f['term']}' — {f['reason']}")
            elif msg.get("type") == "flushed":
                break
        print("\ndone.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--lang", default="de", choices=["de", "en"])
    ap.add_argument("--url", default="ws://localhost:8000/ws/transcribe")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    asyncio.run(run(a.wav, a.lang, a.url, a.fast))
