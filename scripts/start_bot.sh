#!/usr/bin/env bash
# Waits for the LLM server, then starts the Telegram bot.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
set -a; source .env; set +a
echo "Waiting for the LLM at $LLM_BASE_URL ..."
until curl -sf "$LLM_BASE_URL/models" >/dev/null; do sleep 2; done
echo "LLM is up. Starting bot — open Telegram and message your bot /start"
exec python bot.py
