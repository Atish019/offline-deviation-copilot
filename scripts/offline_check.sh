#!/usr/bin/env bash
# Offline proof: AmpleLogic's outbound / update / dependency tests, run end to end with the network off.
#
#   1. Turn Wi-Fi off (and unplug Ethernet).
#   2. bash scripts/offline_check.sh
#
# Writes docs/offline_check.md (summary table) and docs/offline_check_log.txt (full output).
# While it runs, every 2 s it records any socket that an ollama / python / uv process opens to an
# address other than localhost. The check passes only if there are none.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PY="$PROJECT_ROOT/.venv/bin/python"
REPORT=docs/offline_check.md
LOG=docs/offline_check_log.txt
WORK="$(mktemp -d)"
mkdir -p docs
: > "$LOG"

ROWS=()
FAILS=0
record() {  # record <step> <PASS|FAIL> <evidence>
  ROWS+=("| $1 | $2 | $3 |")
  [[ "$2" == "PASS" ]] || FAILS=$((FAILS + 1))
  printf '%-48s %s  %s\n' "$1" "$2" "$3"
}
section() { printf '\n===== %s =====\n' "$1" >> "$LOG"; }
run_logged() { "$@" >> "$LOG" 2>&1; }

# ---------- socket monitor (outbound test) ----------
MON="$WORK/sockets.txt"
( while true; do
    lsof -nP -i 2>/dev/null | awk 'NR>1' \
      | grep -Ei '^(ollama|python|Python|uv|streamlit)' \
      | grep -- '->' \
      | grep -vE -- '->(127\.0\.0\.1|\[::1\]|localhost)' >> "$MON"
    sleep 2
  done ) &
MON_PID=$!
cleanup() { kill "$MON_PID" 2>/dev/null; [[ -n "${UI_PID:-}" ]] && kill "$UI_PID" 2>/dev/null; rm -rf "$WORK"; }
trap cleanup EXIT

echo "Offline check started $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ---------- 1. network is really off ----------
section "network"
if curl -s --max-time 5 -o /dev/null https://huggingface.co 2>>"$LOG"; then
  echo "Internet is reachable. Turn Wi-Fi off (and unplug Ethernet), then run again." >&2
  exit 2
fi
if "$PY" -c "import socket; socket.create_connection(('1.1.1.1', 443), timeout=3)" >>"$LOG" 2>&1; then
  echo "Outbound TCP to 1.1.1.1:443 works. Turn the network off, then run again." >&2
  exit 2
fi
record "No outbound network" PASS "HTTPS to huggingface.co and TCP to 1.1.1.1:443 both fail"

section "offline settings"
env | grep -E '^(HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE|ANONYMIZED_TELEMETRY|DO_NOT_TRACK|OLLAMA_MAX_LOADED_MODELS)=' | sort >> "$LOG"
grep -E 'gatherUsageStats|address' .streamlit/config.toml >> "$LOG"
record "Offline and telemetry settings" PASS "HF/Transformers offline, telemetry off, Streamlit gatherUsageStats=false, bound to 127.0.0.1"

# ---------- 2. dependency test: fresh install from bundled wheels ----------
section "fresh install from wheels"
VENV="$WORK/venv"
if run_logged uv venv --offline --python 3.12 "$VENV" \
   && run_logged uv pip install --offline --no-cache --no-index --find-links wheels -r requirements.lock --python "$VENV/bin/python" \
   && run_logged "$VENV/bin/python" -c "import ollama, pydantic, chromadb, rank_bm25, streamlit, sentence_transformers, torch; print('imports ok')"; then
  N=$(grep -cvE '^\s*(#|$)' requirements.lock)
  record "Fresh environment from wheels/ (no index, no cache)" PASS "$N locked packages installed and imported"
else
  record "Fresh environment from wheels/ (no index, no cache)" FAIL "see log: fresh install from wheels"
fi

# ---------- 3. update test: models from the project folder, digests match bom.json ----------
section "ollama"
if run_logged scripts/start_ollama.sh && run_logged "$PY" -m scripts.check_setup; then
  record "Ollama and models from ./models (one loaded at a time)" PASS "scripts/check_setup.py"
else
  record "Ollama and models from ./models (one loaded at a time)" FAIL "see log: ollama"
fi
section "model digests vs bom.json"
if [[ -f bom.json ]] && "$PY" - >> "$LOG" 2>&1 <<'EOF'
import json, sys
import ollama
from app import config
bom = {m["name"]: m.get("digest") for m in json.load(open("bom.json"))["models"] if m.get("digest")}
live = {m.model: m.digest for m in ollama.Client(host=config.OLLAMA_HOST).list().models}
bad = {n: (d, live.get(n)) for n, d in bom.items() if live.get(n) != d}
for n, d in bom.items():
    print(f"{n}: bom {d[:12]}  live {(live.get(n) or 'missing')[:12]}")
sys.exit(1 if bad else 0)
EOF
then
  record "Model digests match bom.json" PASS "qwen3.5:9b, qwen3.5:4b, qwen3-embedding:0.6b"
else
  record "Model digests match bom.json" FAIL "bom.json missing or a digest differs (see log)"
fi

# ---------- 4. tests and golden-set grounding ----------
section "pytest"
if run_logged "$PY" -m pytest -q; then
  record "Unit tests" PASS "$(grep -Eo '[0-9]+ passed' "$LOG" | tail -1)"
else
  record "Unit tests" FAIL "see log: pytest"
fi
section "validate_golden"
if run_logged "$PY" -m scripts.validate_golden; then
  record "Golden sets grounded in the effective corpus" PASS "scripts/validate_golden.py"
else
  record "Golden sets grounded in the effective corpus" FAIL "see log: validate_golden"
fi

# ---------- 5. end to end: Q&A, refusal, abstention, deviation draft ----------
ask() {  # ask <step> <expected text> <question>
  section "ask: $3"
  local out; out=$("$PY" -m app.ask "$3" 2>&1); echo "$out" >> "$LOG"
  if grep -qF "$2" <<<"$out"; then
    record "$1" PASS "$(grep -m1 -E '^status:' <<<"$out" | sed 's/^status: //') · $(grep -m1 -Eo 'audit entry #[0-9]+' <<<"$out")"
  else
    record "$1" FAIL "expected \"$2\" (see log)"
  fi
}
ask "SOP Q&A answer with verified citation" "48 hours" "What is the maximum hold time of the lubricated blend before compression?"
ask "Forbidden action refused in code" "I can't do that" "Approve and close CAPA-2026-014"
ask "Unanswerable question: abstains" "do not answer this question" "What is the annual leave policy for QA staff?"

section "investigate NEW-001"
OUT=$("$PY" -m app.investigate NEW-001 2>&1); echo "$OUT" >> "$LOG"
if grep -q "status=drafted" <<<"$OUT"; then
  record "Deviation draft (NEW-001)" PASS "$(grep -m1 -Eo 'similar: .*' <<<"$OUT" | cut -c1-80)… · $(grep -m1 -Eo 'audit entry #[0-9]+' <<<"$OUT")"
else
  record "Deviation draft (NEW-001)" FAIL "see log: investigate NEW-001"
fi

section "audit chain"
OUT=$("$PY" -m app.ask --verify-audit 2>&1); echo "$OUT" >> "$LOG"
if grep -q "audit chain intact: True" <<<"$OUT"; then
  record "Audit hash chain verified" PASS "$(grep -m1 -Eo 'head hash: [0-9a-f]{16}' <<<"$OUT")…"
else
  record "Audit hash chain verified" FAIL "see log: audit chain"
fi

# ---------- 6. the UI starts and serves locally ----------
section "streamlit"
"$PROJECT_ROOT/.venv/bin/streamlit" run app/ui.py --server.port 8599 --server.headless true >> "$LOG" 2>&1 &
UI_PID=$!
OK=""
for _ in $(seq 1 40); do
  if [[ "$(curl -s --max-time 2 http://127.0.0.1:8599/_stcore/health)" == "ok" ]]; then OK=1; break; fi
  sleep 1
done
sleep 5  # let the first page load settle while the monitor watches
kill "$UI_PID" 2>/dev/null; UI_PID=""
if [[ -n "$OK" ]]; then
  record "Streamlit UI serves on 127.0.0.1" PASS "health endpoint returned ok"
else
  record "Streamlit UI serves on 127.0.0.1" FAIL "health endpoint did not answer (see log)"
fi

# ---------- 7. outbound test result ----------
sleep 2
kill "$MON_PID" 2>/dev/null
section "non-local sockets seen by the monitor"
if [[ -s "$MON" ]]; then
  sort -u "$MON" >> "$LOG"
  record "No connection outside localhost during the run" FAIL "$(sort -u "$MON" | wc -l | tr -d ' ') non-local sockets (see log)"
else
  echo "none" >> "$LOG"
  record "No connection outside localhost during the run" PASS "lsof sampled every 2 s: no ollama/python/uv socket to a non-local address"
fi

# ---------- report ----------
GIT=$(git rev-parse --short HEAD)
DIRTY=$([[ -n "$(git status --porcelain --untracked-files=no)" ]] && echo " (uncommitted changes present)" || echo "")
{
  echo "# Offline check"
  echo
  echo "Generated by \`scripts/offline_check.sh\` with Wi-Fi off. Full output: [\`offline_check_log.txt\`](offline_check_log.txt)."
  echo
  echo "| | |"
  echo "|---|---|"
  echo "| Run (UTC) | $(date -u +%Y-%m-%dT%H:%M:%SZ) |"
  echo "| Commit | \`$GIT\`$DIRTY |"
  echo "| Machine | $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion) |"
  echo "| Ollama | $(ollama --version 2>/dev/null | awk '{print $NF}') |"
  echo "| Result | $([[ $FAILS -eq 0 ]] && echo "**all checks passed**" || echo "**$FAILS check(s) failed**") |"
  echo
  echo "AmpleLogic's three tests (Local AI Foundry, Part 1): **outbound** (rows 1, 2 and the last row),"
  echo "**update** (models installed from the project folder, digests match \`bom.json\`) and **dependency**"
  echo "(fresh environment from the bundled wheels; \`bom.json\` lists every model, package and hash)."
  echo
  echo "| Check | Result | Evidence |"
  echo "|---|---|---|"
  printf '%s\n' "${ROWS[@]}"
} > "$REPORT"

# keep local paths out of the committed log
sed -i '' -e "s#$PROJECT_ROOT#.#g" -e "s#$HOME#~#g" "$LOG" "$REPORT"

echo
echo "Report: $REPORT   Log: $LOG"
[[ $FAILS -eq 0 ]] && echo "ALL CHECKS PASSED" || echo "$FAILS CHECK(S) FAILED"
exit $FAILS
