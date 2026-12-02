"""Drop-off voice agent: LLM tool-calling loop + output grounding guard.

The LLM is behind a tiny interface so the same loop runs against
 - MockLLM (deterministic, offline; used in tests/sim) and
 - GroqLLM (real tool-use over Groq's OpenAI-compatible API; see llm_groq.py).
Guardrail: any figure the agent speaks must appear in a tool result from the
system of record, else the utterance is blocked and the call is handed to a human.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Protocol
from .models import Applicant, Objection
from .loan_system import LoanSystem

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
SAFE_FALLBACK = "Let me connect you with a colleague who can confirm the exact details."

SYSTEM_PROMPT = """You are a voice assistant for an Indian NBFC calling a customer who left a
personal-loan application. Goals: find the ONE real reason they stopped, resolve it with tools,
send them back to the exact step. Rules: never state any rate, EMI, fee or date that did not
come from a tool result in this call; never promise approval; never pressure; if the customer
asks to stop, says do-not-call, is distressed or angry, or asks something outside your tools,
call transfer_to_human or end the call. Disclose you are an AI and that the call is recorded.
Keep turns under 25 words (voice). Keep turns under 25 words (voice). Reply in the customer's 
language (given below), writing figures as digits. To mention any tenure other than the current one, 
call reprice for it FIRST; never offer or name a figure you have not fetched."""


def _nums(obj) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _nums(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _nums(v)
    else:
        for m in NUM.findall(str(obj)):
            out.add(_norm(m))
    return out


def _norm(tok: str) -> str:
    t = tok.replace(",", "")
    try:
        f = float(t)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return t


def ungrounded_numbers(utterance: str, allowed: set[str]) -> list[str]:
    return [n for n in (_norm(m) for m in NUM.findall(utterance)) if n not in allowed]


class LLM(Protocol):
    def step(self, system: str, history: list[dict], tools: list[str]) -> dict:
        """-> {"tool_calls": [{"name","args"}...]} | {"say": str, "end": bool}"""


@dataclass
class CallResult:
    outcome: str                      # recovered_link | callback | handoff | declined | opted_out
    objection: Objection
    transcript: list[tuple[str, str]] = field(default_factory=list)
    tool_trace: list[str] = field(default_factory=list)
    guard_blocks: int = 0
    history: list[dict] = field(default_factory=list)
    done: bool = False
    error: str = ""


GREETING = ("Hi, I'm an AI assistant from the loan team; this call is recorded. "
            "Is now a good time to help finish your application?")
OUTCOME_BY_TOOL = {"deep_link": "recovered_link", "schedule_callback": "callback",
                   "transfer_to_human": "handoff"}


def _allowed_numbers(a: Applicant, history: list[dict]) -> set[str]:
    """Figures the agent may speak: system-of-record tool results + what the customer said."""
    allowed = _nums({"req": [a.requested_amount, a.tenure_months]})
    for m in history:
        if m["role"] in ("user", "tool"):
            allowed |= _nums(m["content"])
    return allowed


class VoiceAgent:
    TOOLS = ["get_offer", "reprice", "key_fact_statement", "foreclosure_policy", "explain_aa",
             "deep_link", "schedule_callback", "transfer_to_human"]
    MAX_HOPS = 6

    def __init__(self, llm: LLM, system: LoanSystem, max_turns: int = 8):
        self.llm, self.system, self.max_turns = llm, system, max_turns

    def _exec(self, a: Applicant, name: str, args: dict) -> dict:
        s = self.system
        try:
            return {
                "get_offer": lambda: s.get_offer(a),
                "reprice": lambda: s.reprice(a, int(args["tenure_months"])),
                "key_fact_statement": lambda: s.key_fact_statement(a),
                "foreclosure_policy": lambda: s.foreclosure_policy(),
                "explain_aa": lambda: s.explain_aa(),
                "deep_link": lambda: s.deep_link(a),
                "schedule_callback": lambda: s.schedule_callback(a, str(args.get("when", "tomorrow 11:00"))[:40]),
                "transfer_to_human": lambda: s.transfer_to_human(a, str(args.get("reason", "other"))[:80]),
            }[name]()
        except (KeyError, ValueError, TypeError):      # malformed model args -> tool error, not a crash
            return {"ok": False, "reason": "invalid_arguments"}

    @staticmethod
    def new_history() -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "assistant", "content": GREETING}]

    def turn(self, a: Applicant, history: list[dict], user_text: str) -> CallResult:
        """One customer turn. STATELESS: all state lives in `history` (serverless friendly)."""
        h = [dict(m) for m in (history or self.new_history())]
        res = CallResult("declined", Objection.UNKNOWN, history=h)
        for m in h:                                   # recover state from history
            if m.get("outcome"):
                res.outcome = m["outcome"]
            if m.get("objection"):
                res.objection = Objection(m["objection"])
            if m["role"] == "tool":
                res.tool_trace.append(m["name"])
        h.append({"role": "user", "content": user_text[:500]})
        system = SYSTEM_PROMPT + f"\nCustomer language code: {a.language}."
        feedback, retried = None, False        # transient corrective note; never stored in history
        for _ in range(self.MAX_HOPS):
            view = h + [{"role": "user", "content": feedback}] if feedback else h
            out = self.llm.step(system, view, self.TOOLS)
            if "llm_error" in out:
                res.error = out["llm_error"]
                self._exec(a, "transfer_to_human", {"reason": "llm_unavailable"})
                h.append({"role": "assistant", "content": SAFE_FALLBACK, "end": True, "outcome": "handoff"})
                res.outcome, res.done = "handoff", True
                break
            if "tool_calls" in out:
                calls = [dict(tc, id=tc.get("id") or f"call_{len(h)}_{i}")
                         for i, tc in enumerate(out["tool_calls"]) if tc["name"] in self.TOOLS]  # allow-list
                if not calls:
                    continue
                msg = {"role": "assistant", "content": None, "tool_calls": calls}
                if out.get("objection"):
                    res.objection = Objection(out["objection"])   # accepts enum or str
                    msg["objection"] = res.objection.value
                h.append(msg)
                for tc in calls:
                    r = self._exec(a, tc["name"], tc.get("args") or {})
                    h.append({"role": "tool", "name": tc["name"], "call_id": tc["id"], "content": r})
                    res.tool_trace.append(tc["name"])
                    if tc["name"] in OUTCOME_BY_TOOL:
                        res.outcome = msg["outcome"] = OUTCOME_BY_TOOL[tc["name"]]
                continue
            say = out["say"].strip()
            msg = {"role": "assistant", "content": say}
            bad = ungrounded_numbers(say, _allowed_numbers(a, h))
            if bad and not retried:                   # first miss: let the model correct itself once
                res.guard_blocks += 1
                retried = True
                res.error = f"guard blocked draft with ungrounded figures {bad} (retrying): {say[:120]!r}"
                feedback = (f"[system] Your draft mentioned figures {bad} that no tool returned. Call the right tool "
                            "(e.g. reprice for another tenure) or reply without those figures.")
                continue
            if bad:                                   # second miss: block, don't improvise
                res.guard_blocks += 1
                msg["content"] = SAFE_FALLBACK
                msg["blocked_numbers"] = bad
                res.error = f"grounding guard blocked ungrounded figures {bad} twice: {say[:160]!r}"
                self._exec(a, "transfer_to_human", {"reason": f"ungrounded:{bad}"})
                res.outcome = msg["outcome"] = "handoff"
                out = {"end": True}
            if out.get("optout"):
                res.outcome = msg["outcome"] = "opted_out"
            if out.get("end") or res.outcome in ("callback", "handoff", "opted_out"):
                msg["end"] = res.done = True
            h.append(msg)
            break
        else:                                         # too many tool hops: safe exit
            res.error = "agent exceeded tool-hop limit (model kept calling tools without answering)"
            h.append({"role": "assistant", "content": SAFE_FALLBACK, "end": True, "outcome": "handoff"})
            res.outcome, res.done = "handoff", True
        res.history = h
        res.transcript = [("agent" if m["role"] == "assistant" else "customer", m["content"])
                          for m in h if m["role"] in ("user", "assistant") and m.get("content")]
        return res

    def run(self, a: Applicant, customer_turns: list[str]) -> CallResult:
        """Convenience for tests/simulation: drive several turns in-process."""
        history, res = self.new_history(), CallResult("declined", Objection.UNKNOWN)
        guard = 0
        for text in customer_turns[: self.max_turns]:
            res = self.turn(a, history, text)
            history, guard = res.history, guard + res.guard_blocks
            if res.done:
                break
        res.guard_blocks = guard
        return res


class MockLLM:
    """Deterministic policy standing in for the model. Intent detection is keyword-based
    here; the real model does it multilingually (see README)."""
    KW = {
        Objection.RATE_EMI: ["emi", "rate", "interest", "expensive", "costly", "high"],
        Objection.NEEDS_TIME: ["time", "busy", "later", "tomorrow", "think"],
        Objection.BANK_DATA_FEAR: ["bank", "statement", "data", "password", "otp", "share"],
        Objection.TRUST: ["fraud", "scam", "trust", "safe", "fee", "hidden", "rbi"],
        Objection.TECHNICAL: ["error", "crash", "stuck", "not working", "app", "slow", "failed"],
    }

    def __init__(self):
        self.phase = {}

    @staticmethod
    def classify(text: str) -> Objection:
        t = text.lower()
        best, score = Objection.UNKNOWN, 0
        for ob, kws in MockLLM.KW.items():
            s = sum(k in t for k in kws)
            if s > score:
                best, score = ob, s
        return best

    def step(self, system, history, tools):
        user_turns = [m for m in history if m["role"] == "user"]
        last = user_turns[-1]["content"].lower()
        tools_done = [m["name"] for m in history if m["role"] == "tool"]
        last_role = history[-1]["role"]
        if any(k in last for k in ["stop calling", "do not call", "don't call", "dnd"]):
            return {"say": "Understood. I'll remove you from calls. Sorry for the trouble.",
                    "end": True, "optout": True}
        if any(k in last for k in ["angry", "harass", "complaint", "useless", "cheat"]):
            if "transfer_to_human" not in tools_done:
                return {"tool_calls": [{"name": "transfer_to_human", "args": {"reason": "negative_sentiment"}}]}
            return {"say": "I'm sorry. Connecting you to a senior colleague now.", "end": True}
        n = len(user_turns)
        if n == 1:                                           # diagnose + resolve
            ob = self.classify(last)
            if last_role == "user":
                calls = {
                    Objection.RATE_EMI: [{"name": "get_offer"}, {"name": "reprice", "args": {"tenure_months": 36}}],
                    Objection.NEEDS_TIME: [{"name": "schedule_callback", "args": {"when": "tomorrow 11:00"}}],
                    Objection.BANK_DATA_FEAR: [{"name": "explain_aa"}],
                    Objection.TRUST: [{"name": "key_fact_statement"}, {"name": "foreclosure_policy"}],
                    Objection.TECHNICAL: [{"name": "deep_link"}],
                    Objection.UNKNOWN: [{"name": "transfer_to_human", "args": {"reason": "unclear"}}],
                }[ob]
                return {"tool_calls": calls, "objection": ob}
            res = {m["name"]: m["content"] for m in history if m["role"] == "tool"}
            ob = self.classify(user_turns[0]["content"])
            if ob == Objection.RATE_EMI:
                o, r = res["get_offer"], res.get("reprice", {})
                if r.get("ok"):
                    return {"say": f"Your current EMI is ₹{o['emi']} for {o['tenure_months']} months at "
                                   f"{o['rate_pa']}%. Over {r['tenure_months']} months it's ₹{r['emi']}. "
                                   "Shall I send you back to continue?"}
                return {"say": f"Your EMI is ₹{o['emi']} at {o['rate_pa']}%. Want a colleague to explore options?"}
            if ob == Objection.NEEDS_TIME:
                return {"say": f"No problem, I've booked a callback {res['schedule_callback']['when']}.", "end": True}
            if ob == Objection.BANK_DATA_FEAR:
                return {"say": res["explain_aa"]["text"] + " Shall I send you the link?"}
            if ob == Objection.TRUST:
                k = res["key_fact_statement"]
                return {"say": f"Total cost is {k['apr_pct']}% APR, EMI ₹{k['emi']}, no hidden charges. "
                               f"{res['foreclosure_policy']['text']} Shall I send the full statement?"}
            if ob == Objection.TECHNICAL:
                return {"say": "Sorry about that. I've sent a link that resumes exactly where you stopped.", "end": True}
            return {"say": "Let me connect you with a colleague.", "end": True}
        # second customer turn: confirmation
        if any(k in last for k in ["yes", "ok", "sure", "send", "haan", "theek"]):
            if "deep_link" not in tools_done:
                return {"tool_calls": [{"name": "deep_link"}]}
            return {"say": "Done, I've sent the link to your WhatsApp. Thanks for your time.", "end": True}
        return {"say": "No problem. You can resume any time from the app. Thank you.", "end": True}
