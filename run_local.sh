#!/usr/bin/env bash
# Fraud Sentinel - local launcher (macOS / Linux)
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
./.venv/bin/pip install --quiet --upgrade pip
./.venv/bin/pip install --quiet -r requirements.txt
exec ./.venv/bin/streamlit run app.py --server.port 8501
