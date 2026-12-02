"""Vercel entrypoint (FastAPI, zero-config). Stateless: the client carries the call history.
Run locally:  uvicorn app:app --reload      Deploy: `vercel` (see README)."""
from __future__ import annotations
import hashlib, hmac, json, os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from loan_agent.models import Applicant, Consents, Stage, Channel
from loan_agent.loan_system import LoanSystem
from loan_agent.agent import VoiceAgent, MockLLM
from loan_agent import compliance, simulate
from loan_agent.llm_groq import GroqLLM, GroqError, DEFAULT_MODEL, DEFAULT_FALLBACK
from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="Agentic loan drop-off recovery", docs_url="/api/docs", openapi_url="/api/openapi.json")
IST = timezone(timedelta(hours=5, minutes=30))
MAX_HISTORY, MAX_TURNS = 60, 10


class ApplicantIn(BaseModel):
    language: str = "hi"
    stage: Stage = Stage.OFFER
    requested_amount: int = Field(100000, ge=10000, le=1000000)
    tenure_months: int = Field(12, ge=6, le=60)
    offered_rate_pa: float = Field(18.0, ge=8, le=48)
    monthly_income: int = Field(40000, ge=10000, le=1000000)
    marketing_calls: bool = True
    call_recording: bool = True
    dnd_registered: bool = False
    hour: int | None = Field(None, ge=0, le=23, description="simulate local hour; default = now (IST)")

    def build(self) -> Applicant:
        return Applicant(id="demo", language=self.language, stage=self.stage,
                         requested_amount=self.requested_amount, tenure_months=self.tenure_months,
                         offered_rate_pa=self.offered_rate_pa, monthly_income=self.monthly_income,
                         bureau_score=720, consents=Consents(self.marketing_calls, self.call_recording,
                                                             True, self.dnd_registered),
                         last_active=datetime.now(IST) - timedelta(hours=3))

    def now(self) -> datetime:
        n = datetime.now(IST)
        return n.replace(hour=self.hour) if self.hour is not None else n


class TurnIn(BaseModel):
    applicant: ApplicantIn = ApplicantIn()
    history: list[dict] = []
    user_text: str = Field("", max_length=500)
    sig: str = ""                    # server signature of `history`
    provider: str = "groq"           # "groq" | "mock"


def _auth(token: str | None):
    need = os.environ.get("APP_TOKEN")                      # optional: protect your Groq quota
    if need and token != need:
        raise HTTPException(401, "bad or missing x-app-token")


@app.get("/api/health")
def health():
    return {"ok": True, "groq_key_set": bool(os.environ.get("GROQ_API_KEY")),
            "model": os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
            "fallback_model": os.environ.get("GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK),
            "token_required": bool(os.environ.get("APP_TOKEN"))}


@app.post("/api/gate")
def gate(a: ApplicantIn, x_app_token: str | None = Header(None)):
    _auth(x_app_token)
    d = compliance.check(a.build(), Channel.VOICE, a.now())
    return {"allowed": d.allowed, "reason": d.reason}


def _secret() -> bytes:
    return (os.environ.get("HISTORY_SECRET") or os.environ.get("GROQ_API_KEY") or "dev-only-secret").encode()


def _canon(o):
    """JS has one number type: 18.0 comes back from the browser as 18. Normalise integral floats
    so the signature survives a JSON round trip through JavaScript."""
    if isinstance(o, float) and o.is_integer():
        return int(o)
    if isinstance(o, dict):
        return {k: _canon(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_canon(v) for v in o]
    return o


def _sign(history: list[dict]) -> str:
    payload = json.dumps(_canon(history), sort_keys=True, default=str, separators=(",", ":"))
    return hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()
    

@app.post("/api/turn")
def turn(t: TurnIn, x_app_token: str | None = Header(None)):
    _auth(x_app_token)
    if len(t.history) > MAX_HISTORY or sum(m.get("role") == "user" for m in t.history) >= MAX_TURNS:
        raise HTTPException(400, "call too long: start a new call")
    # History carries tool results that the grounding guard trusts, so it must be server-signed:
    # a client that could forge a tool message could make any rate/EMI "grounded".
    if t.history and not hmac.compare_digest(t.sig, _sign(t.history)):
        raise HTTPException(400, "history signature mismatch")
    a = t.applicant.build()
    d = compliance.check(a, Channel.VOICE, t.applicant.now())        # gate EVERY call, fail-closed
    if not d.allowed:
        return {"blocked": True, "reason": d.reason, "history": [], "transcript": [], "sig": ""}
    try:
        llm = MockLLM() if t.provider == "mock" else GroqLLM()
    except GroqError as e:
        raise HTTPException(503, f"{e}. Set GROQ_API_KEY or use provider=mock")
    agent = VoiceAgent(llm, LoanSystem())
    if not t.history and not t.user_text:                           # start of call: greeting only
        h = agent.new_history()
        return {"blocked": False, "history": h, "sig": _sign(h), "transcript": [("agent", h[1]["content"])],
                "outcome": "declined", "done": False, "tool_trace": [], "guard_blocks": 0}
    r = agent.turn(a, t.history, t.user_text)
    return {"blocked": False, "history": r.history, "sig": _sign(r.history), "transcript": r.transcript,
            "outcome": r.outcome, "objection": r.objection.value, "done": r.done, "tool_trace": r.tool_trace, 
            "guard_blocks": r.guard_blocks, "error": r.error, "audit": agent.system.audit}


@app.get("/api/simulate")
def sim(n: int = 4000, holdout: float = 0.1, seed: int = 7, x_app_token: str | None = Header(None)):
    _auth(x_app_token)
    return simulate.run(n=max(500, min(n, 5000)), holdout=max(0.05, min(holdout, 0.5)), seed=seed)


@app.get("/", include_in_schema=False)
def index():
    """Local dev convenience; on Vercel public/index.html is served by the CDN."""
    return FileResponse(Path(__file__).parent / "public" / "index.html")

@app.get("/api/llm-check")
def llm_check(x_app_token: str | None = Header(None)):
    """Pings Groq once per configured model and returns the raw status/error."""
    _auth(x_app_token)
    try:
        return {"results": GroqLLM().ping()}
    except GroqError as e:
        raise HTTPException(503, str(e))
