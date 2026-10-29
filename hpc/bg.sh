#!/bin/bash
# Run/inspect long login-node tasks (like setup_env.sh) in the background, tracked by PID file.
#   bash hpc/bg.sh start <name> <command...>   start, log to logs/<name>.log
#   bash hpc/bg.sh status <name>              RUNNING/FINISHED (+exit code), key lines, log tail
#   bash hpc/bg.sh wait <name> [max_seconds]  block until finished (default 540 s), then status
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
action="$1"; name="$2"; shift 2
pidf="logs/$name.pid"; logf="logs/$name.log"; rcf="logs/$name.rc"

running() { [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; }

case "$action" in
  start)
    running && { echo "$name already running (pid $(cat "$pidf"))"; exit 1; }
    rm -f "$rcf"
    nohup bash -c '"$@"; echo $? > "'"$rcf"'"' _ "$@" > "$logf" 2>&1 < /dev/null &
    echo $! > "$pidf"; echo "started $name (pid $!), log: $logf" ;;
  wait)
    for _ in $(seq 1 $(( ${1:-540} / 10 ))); do running || break; sleep 10; done
    exec bash "$0" status "$name" ;;
  status)
    if running; then echo "== $name: RUNNING (pid $(cat "$pidf"))"; else echo "== $name: FINISHED, exit code $(cat "$rcf" 2>/dev/null || echo unknown)"; fi
    grep -E '^==|[Ee]rror|Traceback|FAILED|OK' "$logf" | tail -20
    echo "-- last lines:"; tail -5 "$logf" ;;
esac
