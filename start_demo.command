#!/bin/bash
cd "$(dirname "$0")"
osascript -e 'tell application "Terminal" to do script "cd '"$PWD"' && source .venv/bin/activate && PORT=5050 python backend/app.py"'
osascript -e 'tell application "Terminal" to do script "cd '"$PWD"'/frontend && npm run dev"'
sleep 10
open http://localhost:3000
