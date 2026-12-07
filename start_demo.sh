#!/usr/bin/env bash
# Start the full ViewShield demo on this laptop (Live AI with Ollama).
# Usage, from the project folder:   bash start_demo.sh
# Stop it with Ctrl + C.
set -e
cd "$(dirname "$0")"

MODEL="qwen2.5-coder:7b"

echo "1/3  Starting Ollama ..."
brew services start ollama >/dev/null 2>&1 || true
for _ in $(seq 1 30); do
  curl -s http://localhost:11434/api/tags >/dev/null && break
  sleep 1
done

echo "2/3  Loading the AI model into memory (first time can take ~30 s) ..."
ollama run "$MODEL" "Reply with OK" >/dev/null

echo "3/3  Opening the dashboard at http://localhost:8501 ..."
echo "     In the sidebar choose 'Live AI' to type your own questions."
exec .venv/bin/streamlit run kashyap/dashboard.py
