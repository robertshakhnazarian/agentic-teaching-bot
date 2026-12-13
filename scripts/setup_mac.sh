#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon). Run from the repo root:  bash scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v brew >/dev/null; then
  echo "Homebrew is missing. Install it first:"
  echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
  exit 1
fi
command -v llama-server >/dev/null || brew install llama.cpp
command -v python3.12 >/dev/null || brew install python@3.12

[ -d .venv ] || python3.12 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

[ -f .env ] || { cp .env.example .env; echo ">> Created .env — set TELEGRAM_BOT_TOKEN; fill SMTP_* for real email, or keep EMAIL_DRY_RUN=1 for safe testing."; }
[ -f examples/sample_slides.pdf ] || python examples/make_sample_slides.py
python -m pytest -q
echo
echo "Setup done. Next:"
echo "  Terminal 1:  bash scripts/start_llm.sh      (first run downloads the model, ~4.7 GB)"
echo "  Terminal 2:  bash scripts/start_bot.sh"
