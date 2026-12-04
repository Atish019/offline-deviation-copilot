#!/usr/bin/env bash
# Starts the Ollama server with the project's settings (models in ./models/ollama,
# one model loaded at a time). Logs go to logs/ollama.log.
set -euo pipefail
source "$(dirname "$0")/env.sh"

if curl -s "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
  echo "Ollama already running on $OLLAMA_HOST"
  echo "If it was started without scripts/env.sh, stop it (quit the Ollama app / pkill ollama) and re-run this."
  exit 0
fi

nohup ollama serve >"$PROJECT_ROOT/logs/ollama.log" 2>&1 &
for _ in $(seq 1 30); do
  curl -s "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1 && { echo "Ollama up: $(curl -s http://$OLLAMA_HOST/api/version)"; exit 0; }
  sleep 1
done
echo "Ollama did not start; see logs/ollama.log" >&2
exit 1
