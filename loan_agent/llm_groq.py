"""Groq adapter (OpenAI-compatible chat.completions with tool calling). Plain httpx: no SDK, tiny
serverless bundle. Free-tier friendly: short prompts, max_tokens cap, fallback model on 429/5xx.

Env:  GROQ_API_KEY (required) | GROQ_MODEL (default openai/gpt-oss-120b)
      GROQ_FALLBACK_MODEL (default openai/gpt-oss-20b)
Check currently available models / limits: https://console.groq.com/docs/models
"""
from __future__ import annotations
import json, os
import httpx
from dotenv import load_dotenv
load_dotenv()

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"          # strong tool-calling, multilingual
DEFAULT_FALLBACK = "openai/gpt-oss-20b"          # fast, cheap on free-tier tokens

def _fn(name, desc, props=None, req=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": req or []}}}

TOOL_SCHEMAS = [
    _fn("get_offer", "Current offer: amount, tenure, rate, EMI, fee."),
    _fn("reprice", "EMI for a different tenure in months (6-60), same rate.",
        {"tenure_months": {"type": "integer"}}, ["tenure_months"]),
    _fn("key_fact_statement", "APR, fees and KFS link."),
    _fn("foreclosure_policy", "Foreclosure terms."),
    _fn("explain_aa", "Approved Account Aggregator explanation."),
    _fn("deep_link", "Send a link that resumes the exact step."),
    _fn("schedule_callback", "Book a callback.", {"when": {"type": "string"}}),
    _fn("transfer_to_human", "Warm transfer to a human.", {"reason": {"type": "string"}}),
]


class GroqError(RuntimeError):
    pass


def to_openai(system: str, history: list[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": system}]
    for m in history:
        if m["role"] == "user":
            msgs.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": tc["id"], "type": "function",
                 "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args") or {})}}
                for tc in m["tool_calls"]]})
        elif m["role"] == "assistant":
            msgs.append({"role": "assistant", "content": m["content"]})
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": m["call_id"], "content": json.dumps(m["content"])})
    return msgs


class GroqLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 fallback: str | None = None, timeout: float = 8.0, transport=None):
        self.key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.last_error = ""
        self.models = [model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
                       fallback or os.environ.get("GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK)]
        self.client = httpx.Client(timeout=timeout, transport=transport)
        if not self.key:
            raise GroqError("GROQ_API_KEY not set")

    def _post(self, model, system, history, tools):
        body={
            "model": model, "temperature": 0, "max_tokens": 800,
            "messages": to_openai(system, history),
            "tools": [t for t in TOOL_SCHEMAS if t["function"]["name"] in tools],
            "tool_choice": "auto"}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"
        r = self.client.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json=body)
        if r.status_code >= 400:
            raise GroqError(f"{r.status_code}:{r.text[:200]}")
        return r.json()["choices"][0]["message"]

    def step(self, system, history, tools):
        self.errors: list[str] = []
        for model in dict.fromkeys(self.models):            # primary, then fallback
            for _ in range(2):                              # one retry (Groq sometimes emits a bad tool call)
                try:
                    msg = self._post(model, system, history, tools)
                except (GroqError, httpx.HTTPError) as e:
                    self.errors.append(f"{model}: {e}")
                    if "429" in str(e) or "model" in str(e).lower():
                        break                               # go straight to the fallback model
                    continue
                calls = msg.get("tool_calls") or []
                if calls:
                    out = []
                    for c in calls:
                        try:
                            args = json.loads(c["function"].get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        out.append({"id": c["id"], "name": c["function"]["name"], "args": args})
                    return {"tool_calls": out}
                text = (msg.get("content") or "").strip()
                if text:
                    return {"say": text, "end": False}
        # Never leave a live caller in silence: hand off safely, and say WHY (visible to the operator).
        return {"llm_error": " | ".join(self.errors) or "empty response from model"}

    def ping(self) -> dict:
        """Tiny request per configured model: used by /api/llm-check to debug key/model problems."""
        res = {}
        for model in dict.fromkeys(self.models):
            try:
                r = self.client.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json={
                    "model": model, "max_tokens": 100, "messages": [{"role": "user", "content": "Say OK"}],
                    **({"reasoning_effort": "low"} if "gpt-oss" in model else {})})
                res[model] = "ok" if r.status_code < 400 else f"{r.status_code}: {r.text[:300]}"
            except httpx.HTTPError as e:
                res[model] = f"network error: {type(e)._name_}: {e}"
        return res
