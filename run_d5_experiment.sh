#!/usr/bin/env bash
# ViewShield (Team 6) - one-shot setup + BIRD accuracy experiment for D5.
# Run from the project folder:   bash run_d5_experiment.sh
# Safe to re-run: every stage skips work that is already done.
set -euo pipefail
cd "$(dirname "$0")"
LOG="results/d5_run_log.txt"
mkdir -p results bird
exec > >(tee -a "$LOG") 2>&1
echo "=== ViewShield D5 run started $(date) ==="

# 1. Python environment -------------------------------------------------------
if [ ! -x .venv/bin/python ]; then
  echo "Creating .venv"; python3.11 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r requirements.txt

# 2. Ollama + model --------------------------------------------------------------
if ! command -v ollama >/dev/null 2>&1; then
  echo "Installing Ollama with Homebrew"; brew install ollama
fi
if ! curl -s -m 3 http://localhost:11434/api/tags >/dev/null; then
  echo "Starting Ollama server"; (nohup ollama serve > results/ollama_serve.log 2>&1 &)
  for i in $(seq 1 30); do curl -s -m 2 http://localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi
RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [ "$RAM_GB" -ge 16 ]; then MODEL="qwen2.5-coder:7b"; else MODEL="qwen2.5-coder:3b"; fi
echo "RAM: ${RAM_GB} GB -> model ${MODEL}"
ollama pull "$MODEL"
if ! grep -q "models: \[\"$MODEL\"\]" config.yaml; then
  cp config.yaml config.yaml.bak
  sed -i '' "s|^models: .*|models: [\"$MODEL\"]|" config.yaml
  echo "config.yaml models -> $MODEL (backup in config.yaml.bak)"
fi

# 3. BIRD dev set ----------------------------------------------------------------
if [ ! -f bird/dev/dev.json ] || [ ! -d bird/dev/dev_databases/superhero ]; then
  echo "Downloading BIRD dev set (about 330 MB)"
  TMP=$(mktemp -d)
  curl -L --fail -o "$TMP/dev.zip" https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
  unzip -q "$TMP/dev.zip" -d "$TMP/x"
  INNER=$(dirname "$(find "$TMP/x" -name dev.json -not -path '*/__MACOSX/*' | head -1)")
  if [ ! -d "$INNER/dev_databases" ]; then
    unzip -q "$(find "$TMP/x" -name 'dev_databases.zip' | head -1)" -d "$INNER"
  fi
  mkdir -p bird/dev
  mv "$INNER/dev.json" bird/dev/
  mv "$INNER/dev_databases" bird/dev/
  rm -rf "$INNER/__MACOSX" 2>/dev/null || true
fi
ls bird/dev/dev_databases/superhero/superhero.sqlite bird/dev/dev_databases/california_schools/california_schools.sqlite

# 4. Pipeline --------------------------------------------------------------------
python run.py init
python run.py load
python run.py refactor
python run.py check
caffeinate -i python run.py run
python run.py report

echo "=== ViewShield D5 run finished $(date) ==="
sqlite3 data/results.db "SELECT mode, COUNT(*), ROUND(AVG(correct),3) FROM run GROUP BY mode;"
echo "Done. Tell Claude the run is finished."
