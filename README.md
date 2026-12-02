# Agentic loan drop-off recovery: prototype (Groq + Vercel)

Voice-agent loop with fail-closed compliance gate, grounded numbers, holdout simulation, and a demo UI.
Design rationale: `DESIGN.md`.

## Run locally
    pip install -r requirements.txt pytest
    cp .env.example .env        # put your free key from https://console.groq.com/keys
    export $(grep -v '^#' .env | xargs)
    uvicorn app:app --reload    # http://localhost:8000
    python -m pytest -q tests   # 15 tests, no network or key needed
    python -m loan_agent.simulate

No key? In the UI choose provider "Mock" (offline, deterministic).

## Deploy to Vercel (free Hobby plan is fine)
    npm i -g vercel
    vercel                      # preview;  `vercel --prod` for production
Or push to GitHub and import the repo at vercel.com/new (FastAPI is auto-detected, no build step).
Then add env vars in Project Settings -> Environment Variables:

| Var | Value |
|---|---|
| `GROQ_API_KEY` | your Groq key (required for live LLM) |
| `GROQ_MODEL` | default `openai/gpt-oss-120b` |
| `GROQ_FALLBACK_MODEL` | default `openai/gpt-oss-20b` (used on 429/5xx) |
| `APP_TOKEN` | recommended on a public URL: callers must send `x-app-token` (UI has a field) |
| `HISTORY_SECRET` | optional HMAC secret for call-history signing |

Layout: `app.py` (FastAPI `app`, Vercel entrypoint) · `public/index.html` (demo UI, served by CDN) ·
`loan_agent/` (logic) · `requirements.txt`. The server is stateless: the browser carries the call history,
and it is HMAC-signed so tool results (which the number-grounding guard trusts) cannot be forged.

## API
`GET /api/health` · `POST /api/turn` (gate + one agent turn) · `POST /api/gate` · `GET /api/simulate?n=4000` · `/api/docs`

## Notes
- Groq free-tier limits are per model and change; check https://console.groq.com/docs/rate-limits . The agent uses short
  prompts and `max_tokens=200`, and falls back to the 8B model on 429.
- The applicant is supplied by the UI for demo purposes; in production it comes from the loan system, never from the client.
- Voice in the demo uses the browser's speech recognition/synthesis. Production: telephony + streaming ASR/TTS (see DESIGN.md).
