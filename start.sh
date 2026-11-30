#!/usr/bin/env bash
set -u

echo "[start] Launching background VOICEVOX Song Engine on 127.0.0.1:50021..."
/opt/voicevox_engine/run --host 127.0.0.1 --port 50021 >/tmp/vv.log 2>&1 &
VV_PID=$!

for i in $(seq 1 45); do
    if curl -sf http://127.0.0.1:50021/singers >/dev/null; then
        echo "[start] VOICEVOX Song Engine is ready."
        break
    fi
    if ! kill -0 $VV_PID 2>/dev/null; then
        echo "[start] VOICEVOX died unexpectedly:"
        tail -60 /tmp/vv.log
        exit 1
    fi
    sleep 1
done

exec python -u /app/handler.py
