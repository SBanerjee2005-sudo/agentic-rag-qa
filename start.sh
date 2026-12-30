#!/bin/sh
set -e

uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

echo "Waiting for FastAPI backend on http://127.0.0.1:8000/health..."
i=0
while [ "$i" -lt 60 ]; do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "FastAPI backend is ready."
    break
  fi
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    echo "FastAPI backend exited unexpectedly."
    exit 1
  fi
  i=$((i + 1))
  sleep 1
done

if [ "$i" -ge 60 ]; then
  echo "Timed out waiting for FastAPI backend."
  exit 1
fi

exec streamlit run ui/app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true
