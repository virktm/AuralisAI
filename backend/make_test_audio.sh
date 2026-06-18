#!/usr/bin/env bash
# Generate synthetic DE/EN test clips with macOS built-in TTS (`say`).
# Output: backend/test_audio/*.wav  (16 kHz mono int16 — Auralis native format)
#
# Usage:   ./make_test_audio.sh
# Voices:  `say -v '?'` lists installed voices. Anna (DE) and Samantha (EN)
#          are macOS defaults; download more under System Settings ->
#          Accessibility -> Spoken Content if missing.
#
# The texts deliberately trigger every flagger class:
#   de_critical : critical pairs (Hypotonie, Dysphagie, intrakraniell)
#   de_negation : negation cues ("schließe ich aus", "kein")
#   de_consult  : full consultation -> exercises all ARZTBRIEF sections
#   en_consult  : English flow ("denies", "rule out")
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p test_audio

gen() {  # voice, file, text
  say -v "$1" -o "test_audio/$2" --data-format=LEI16@16000 "$3"
  echo "  test_audio/$2"
}

echo "Generating clips:"
gen Anna de_critical.wav \
  "Der Patient hat eine Hypotonie. Außerdem besteht eine Dysphagie nach dem Schlaganfall."
gen Anna de_negation.wav \
  "Eine intrakranielle Blutung schließe ich aus. Kein Hinweis auf eine Fraktur."
gen Anna de_consult.wav \
  "Der Patient berichtet über Kopfschmerzen seit drei Tagen. \
Der Blutdruck liegt bei 180 zu 110. Die Pupillen sind seitengleich. \
Eine intrakranielle Blutung schließe ich aus. \
Therapie mit Ibuprofen 400 Milligramm. Kontrolle in einer Woche."
gen Samantha en_consult.wav \
  "The patient reports chest pain since yesterday. Blood pressure is 140 over 90. \
The patient denies shortness of breath. We rule out pneumonia. Follow-up next week."

echo
echo "Stream one into a running server:"
echo "  python test_client.py test_audio/de_consult.wav --lang de"
