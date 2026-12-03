#!/bin/sh
set -eu
cd "$(dirname "$0")"
s=studies/closed-world-01
variant=${1:-primary}
case "$variant" in
    primary)
        .venv/bin/python closed_world.py
        .venv/bin/python closed_world_results.py controls
        .venv/bin/python closed_world_verify.py
        set --
        ;;
    order-check)
        test -f "$s/frozen.json"
        set -- --order-check
        ;;
    *) echo "Use primary or order-check" >&2; exit 2 ;;
esac
if /usr/sbin/lsof -nP -iTCP:11583 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Dedicated Ollama port 11583 already in use" >&2
    exit 1
fi
env OLLAMA_HOST=127.0.0.1:11583 OLLAMA_KEEP_ALIVE=30m OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve > "$s/ollama.log" 2>&1 &
model_server_pid=$!
trap 'kill -TERM "$model_server_pid" 2>/dev/null || true' EXIT
i=0
until curl -fsS http://127.0.0.1:11583/api/tags >/dev/null 2>&1; do
    i=$((i+1))
    if [ "$i" -gt 30 ]; then exit 1; fi
    sleep 1
done
node pi-runtime/closed_world_pi.mjs "$@"
kill -TERM "$model_server_pid"
wait "$model_server_pid" || true
trap - EXIT
if [ "$variant" = order-check ]; then
    .venv/bin/python closed_world_order.py
else
    .venv/bin/python -u closed_world_results.py freeze validate summarize
    Rscript --vanilla closed_world_plot.R "$s"
fi
