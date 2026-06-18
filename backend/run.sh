#!/usr/bin/env bash
# Auralis AI — one script: creates the venv, installs deps, makes sure
# Ollama + its models are present, then starts the server. Safe to re-run
# any time — every step below skips itself if it's already done.
set -euo pipefail
cd "$(dirname "$0")"
PROJECT_ROOT="$(cd .. && pwd)"

# Copies an Ollama-managed model's weight blob into a visible project folder
# (e.g. MedGemma-Model/medgemma-4b.gguf) so it shows up next to
# Llama-3.2-3B-Model/ instead of staying hidden in ~/.ollama/models.
export_model_to_local() {
  local model="$1" dest_dir="$2" dest_name="$3"
  local dest_path="$PROJECT_ROOT/$dest_dir/$dest_name"
  if [ -f "$dest_path" ]; then
    return
  fi
  local name="${model%%:*}" tag="${model#*:}"
  [ "$tag" = "$model" ] && tag="latest"
  local manifest="$HOME/.ollama/models/manifests/registry.ollama.ai/library/$name/$tag"
  if [ ! -f "$manifest" ]; then
    echo "  Warning: no local manifest for '$model', can't copy to $dest_dir/."
    return
  fi
  local digest
  digest="$(python3 -c "
import json
d = json.load(open('$manifest'))
print(next(l['digest'] for l in d['layers'] if l['mediaType'] == 'application/vnd.ollama.image.model'))
")"
  local blob="$HOME/.ollama/models/blobs/${digest/:/-}"
  if [ ! -f "$blob" ]; then
    echo "  Warning: blob for '$model' not found at $blob, skipping copy."
    return
  fi
  mkdir -p "$PROJECT_ROOT/$dest_dir"
  echo "  Copying '$model' weights to $dest_dir/$dest_name ..."
  cp "$blob" "$dest_path"
}

echo "==> Python virtual environment"
if [ ! -d venv ]; then
  python3 -m venv venv
fi
source venv/bin/activate

echo "==> Checking Python dependencies"
if python -c "import pkg_resources; pkg_resources.require(open('requirements.txt'))" 2>/dev/null; then
  echo "All Python dependencies already satisfied. Skipping install."
else
  echo "Installing missing/outdated packages..."
  pip install --upgrade pip
  pip install -r requirements.txt
fi

# model_tag|dest_dir|dest_name triples — single source of truth for which
# models exist and where their local copy belongs.
MODEL_SPECS=(
  "medgemma|MedGemma-Model|medgemma-4b.gguf"
  "llama3.2:3b|Llama-3.2-3B-Model|llama3.2-3b-instruct.gguf"
)

echo
echo "==> Checking for Ollama (used for image description + note generation)"
if command -v ollama >/dev/null 2>&1; then
  installed_models="$(ollama list 2>/dev/null | awk 'NR>1 {print $1}')"
  for spec in "${MODEL_SPECS[@]}"; do
    IFS='|' read -r model dest_dir dest_name <<< "$spec"
    dest_path="$PROJECT_ROOT/$dest_dir/$dest_name"
    # Source of truth for "is this model usable" is Ollama's own registry —
    # a file merely existing at dest_path doesn't mean Ollama can serve it
    # (it could be a stale/manually-copied file Ollama never ingested).
    in_ollama=false
    if echo "$installed_models" | grep -q "^${model}\(:latest\)\?$"; then
      in_ollama=true
    fi
    if [ -f "$dest_path" ] && $in_ollama; then
      echo "Model '$model' available in $dest_path. Skipping download."
      continue
    fi
    if $in_ollama; then
      echo "Model '$model' already installed in Ollama. Skipping download."
    else
      echo "Pulling model '$model'..."
      ollama pull "$model"
    fi
    export_model_to_local "$model" "$dest_dir" "$dest_name"
  done
else
  echo "Ollama not found."
  yn="n"
  if [ -t 0 ]; then
    read -p "Install Ollama now via Homebrew? [y/N] " yn
  fi
  if [[ "$yn" =~ ^[Yy]$ ]]; then
    brew install ollama
    installed_models="$(ollama list 2>/dev/null | awk 'NR>1 {print $1}')"
    for spec in "${MODEL_SPECS[@]}"; do
      IFS='|' read -r model dest_dir dest_name <<< "$spec"
      if echo "$installed_models" | grep -q "^${model}\(:latest\)\?$"; then
        echo "Model '$model' already installed in Ollama. Skipping download."
      else
        echo "Pulling model '$model'..."
        ollama pull "$model"
      fi
      export_model_to_local "$model" "$dest_dir" "$dest_name"
    done
  else
    echo "Skipping Ollama. Vision and note generation will run in [STUB] mode"
    echo "until Ollama is installed and 'medgemma' / 'llama3.2:3b' are pulled."
  fi
fi

echo
echo "==> Starting server"
export LLM_MODEL="${LLM_MODEL:-llama3.2:3b}"
exec uvicorn server:app --host 0.0.0.0 --port 8000
