#!/usr/bin/env bash
# Start the Flask API on http://localhost:5000
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
python backend/app.py
