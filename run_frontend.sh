#!/usr/bin/env bash
# Start the Next.js web app on http://localhost:3000
cd "$(dirname "$0")/frontend"
[ -d node_modules ] || npm install
[ -f .env.local ] || cp .env.local.example .env.local
npm run dev
