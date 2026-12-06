#!/usr/bin/env bash
# World Simulator - start the server in the background and open it in the browser.
# Usage:  ./start.sh [--port N] [--no-open]
#   WS_HOST=0.0.0.0 ./start.sh     also reachable from other devices on your network
set -u
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
RUN_DIR="$ROOT/.run"
PID_FILE="$RUN_DIR/server.pid"
PORT_FILE="$RUN_DIR/server.port"
LOG_FILE="$RUN_DIR/server.log"
PY="$ROOT/venv/bin/python"
HOST_ADDR="${WS_HOST:-127.0.0.1}"
OPEN_BROWSER=1

# value of KEY from .env (empty if missing)
env_value() {
  [ -f .env ] || return 0
  grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
}

PORT_PREF="${PORT:-$(env_value PORT)}"
PORT_PREF="${PORT_PREF:-8000}"

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT_PREF="${2:-}"; shift 2 ;;
    --no-open) OPEN_BROWSER=0; shift ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (try --help)"; exit 1 ;;
  esac
done
case "$PORT_PREF" in
  ''|*[!0-9]*) echo "Invalid port: '$PORT_PREF'"; exit 1 ;;
esac

open_url() {
  [ "$OPEN_BROWSER" = "1" ] || return 0
  if command -v open >/dev/null 2>&1; then open "$1"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$1" >/dev/null 2>&1
  fi
}

# ---- checks -------------------------------------------------------------------------------
[ -f backend/main.py ] || { echo "backend/main.py not found. Run this script from the project root."; exit 1; }
[ -x "$PY" ] || { echo "Virtual environment not found at venv/. Create it first:  python3.12 -m venv venv"; exit 1; }
"$PY" -c "import fastapi, uvicorn" 2>/dev/null || {
  echo "Python dependencies are missing. Run:"
  echo "  source venv/bin/activate && pip install --only-binary :all: -r requirements.txt"
  exit 1
}
[ -f frontend/index.html ] || echo "Warning: frontend/index.html not found, only the API will be served."
mkdir -p "$RUN_DIR"

# ---- already running? ---------------------------------------------------------------------
if [ -f "$PID_FILE" ] && [ -f "$PORT_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE")"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null && ps -p "$OLD_PID" -o command= 2>/dev/null | grep -q "uvicorn"; then
    URL="http://127.0.0.1:$(cat "$PORT_FILE")"
    echo "Already running (pid $OLD_PID): $URL"
    open_url "$URL"
    exit 0
  fi
  rm -f "$PID_FILE" "$PORT_FILE"      # stale files from a crashed run
fi

# ---- start Ollama when the AI narrative is enabled (macOS app), non-fatal -------------------
if [ "$(env_value OLLAMA_ENABLED | tr '[:upper:]' '[:lower:]')" = "true" ]; then
  OLLAMA_URL="$(env_value OLLAMA_BASE_URL)"
  OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
  if ! curl -s --max-time 2 "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
    case "$OLLAMA_URL" in
      *localhost*|*127.0.0.1*)
        if command -v open >/dev/null 2>&1; then echo "Starting Ollama..."; open -a Ollama >/dev/null 2>&1 || true; fi ;;
    esac
  fi
fi

# ---- find a free port (first free one from the preferred port, up to +99) -------------------
find_free_port() {
  "$PY" - "$1" << 'PY'
import socket
import sys

start = int(sys.argv[1])
for port in range(start, start + 100):
    try:
        for addr in ("127.0.0.1", ""):          # a port counts as free only if both are free
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.bind((addr, port))
            finally:
                s.close()
        print(port)
        sys.exit(0)
    except OSError:
        continue
sys.exit(1)
PY
}
PORT="$(find_free_port "$PORT_PREF")" || { echo "No free port found between $PORT_PREF and $((PORT_PREF + 99))."; exit 1; }
[ "$PORT" = "$PORT_PREF" ] || echo "Port $PORT_PREF is busy, using $PORT instead."

# ---- launch in the background (survives closing the terminal) --------------------------------
nohup "$PY" -m uvicorn backend.main:app --host "$HOST_ADDR" --port "$PORT" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
disown "$PID" 2>/dev/null || true
echo "$PID" > "$PID_FILE"
echo "$PORT" > "$PORT_FILE"

# ---- wait until the server answers ----------------------------------------------------------
printf "Starting server"
i=0
while [ "$i" -lt 90 ]; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo
    echo "The server stopped unexpectedly. Last log lines:"
    tail -n 30 "$LOG_FILE"
    rm -f "$PID_FILE" "$PORT_FILE"
    exit 1
  fi
  CODE="$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$PORT/api/health" 2>/dev/null || true)"
  case "$CODE" in 200|503) break ;; esac
  printf "."
  i=$((i + 1))
  sleep 1
done
echo
if [ "$i" -ge 90 ]; then
  echo "The server did not answer within 90 s. It is still running; check the log:  tail -f $LOG_FILE"
  exit 1
fi

URL="http://127.0.0.1:$PORT"
echo "World Simulator is running (pid $PID)"
echo "  Open:  $URL"
echo "  API:   $URL/docs"
echo "  Log:   $LOG_FILE"
echo "  Stop:  ./stop.sh"
echo "Earth data loads in the background (10-30 s): the page shows a loading screen until it is ready."
open_url "$URL"