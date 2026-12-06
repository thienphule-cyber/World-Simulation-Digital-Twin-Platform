#!/usr/bin/env bash
# World Simulator - stop the background server started by start.sh.
set -u
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
PID_FILE="$ROOT/.run/server.pid"
PORT_FILE="$ROOT/.run/server.port"

# true only if the pid is alive AND is one of our uvicorn servers (protects against reused pids)
is_ours() {
  [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null && ps -p "$1" -o command= 2>/dev/null | grep -q "uvicorn backend.main:app"
}

PID=""
[ -f "$PID_FILE" ] && PID="$(cat "$PID_FILE" 2>/dev/null)"

# fallback: a server of THIS project started some other way (e.g. uvicorn ... --reload in a terminal)
if ! is_ours "$PID"; then
  PID="$(pgrep -f "$ROOT/venv/bin/python.*uvicorn backend.main:app" | head -n 1 || true)"
fi

if ! is_ours "$PID"; then
  echo "No running World Simulator server found."
  rm -f "$PID_FILE" "$PORT_FILE"
  exit 0
fi

PORT="$(cat "$PORT_FILE" 2>/dev/null || echo '?')"
echo "Stopping World Simulator (pid $PID, port $PORT)..."
kill "$PID" 2>/dev/null || true

i=0
while [ "$i" -lt 20 ] && kill -0 "$PID" 2>/dev/null; do
  sleep 0.5
  i=$((i + 1))
done
if kill -0 "$PID" 2>/dev/null; then
  echo "Still running after 10 s, forcing it to stop."
  kill -9 "$PID" 2>/dev/null || true
fi

rm -f "$PID_FILE" "$PORT_FILE"
echo "Stopped."