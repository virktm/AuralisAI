#!/usr/bin/env bash
# One-shot Kaggle batch test for Auralis AI (run on your Mac):
#   bash backend/run_kaggle_test.sh [limit]
#
# Does everything: deps -> auth check -> dataset download -> server up ->
# batch test -> report -> server down.
set -euo pipefail
cd "$(dirname "$0")"
LIMIT="${1:-10}"
DATASET="macgence/german-medical-speech-dataset"

echo "== 1/5 dependencies =="
python3 -m pip install -q --upgrade pip kaggle websockets
python3 -m pip install -q -r requirements.txt

echo "== 2/5 kaggle credentials =="
if [ ! -f "$HOME/.kaggle/access_token" ] && [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "ERROR: no Kaggle credentials found."
  echo "  Either: echo 'KGAT_yourtoken' > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token"
  echo "  Or:     kaggle.com -> Settings -> API -> Create New Token -> save kaggle.json to ~/.kaggle/"
  exit 1
fi

echo "== 3/5 dataset =="
if [ ! -d kaggle_data ] || [ -z "$(ls -A kaggle_data 2>/dev/null)" ]; then
  kaggle datasets download "$DATASET" -p kaggle_data --unzip
fi
echo "dataset contents (first 10):"
find kaggle_data -type f | head -10
echo "total files: $(find kaggle_data -type f | wc -l | tr -d ' ')"

echo "== 4/5 starting server (port 8000) =="
python3 -m uvicorn server:app --port 8000 >/tmp/auralis_server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 20); do
  curl -s -o /dev/null http://localhost:8000/ && break
  sleep 1
done

echo "== 5/5 batch test (limit=$LIMIT) =="
python3 test_batch.py kaggle_data --lang de --limit "$LIMIT" --report kaggle_report.md

echo
echo "DONE. Reports: backend/kaggle_report.md + backend/kaggle_report.csv"
echo "Server log (model load time, errors): /tmp/auralis_server.log"
