"""FAIL-CLOSED compliance gate. Any missing data, error, or ambiguity => DENY.
Rules are illustrative of RBI Digital Lending / DPDP / TRAI; confirm with counsel."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from .models import Applicant, Channel

CALL_WINDOW = (9, 19)        # 09:00-19:00 local; TRAI permits 09:00-21:00, we use stricter
MAX_VOICE_PER_7D = 2
MAX_ANY_PER_24H = 3
SUPPORTED_LANGS = {"en", "hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or"}  # 11


@dataclass
class Decision:
    allowed: bool
    reason: str


def check(a: Applicant, channel: Channel, now: datetime) -> Decision:
    try:
        return _check(a, channel, now)
    except Exception as e:           # fail closed on ANY error
        return Decision(False, f"gate_error:{type(e).__name__}")


def _check(a: Applicant, channel: Channel, now: datetime) -> Decision:
    c = a.consents
    if channel == Channel.IN_APP:
        return Decision(True, "in_app_ok")           # first-party, no outbound contact
    if channel == Channel.WHATSAPP:
        if not c.whatsapp:
            return Decision(False, "no_whatsapp_consent")
    if channel == Channel.VOICE:
        if not c.marketing_calls:
            return Decision(False, "no_call_consent")
        if c.dnd_registered:
            return Decision(False, "dnd_registered")
        if not c.call_recording:
            return Decision(False, "no_recording_consent")   # we record all calls: no consent, no call
        lo, hi = CALL_WINDOW
        ## TODO
        if not lo <= now.hour < hi:
            return Decision(False, "outside_calling_window")
        if a.language not in SUPPORTED_LANGS:
            return Decision(False, "unsupported_language")
        week = [t for t, ch in a.touches if ch == Channel.VOICE and now - t < timedelta(days=7)]
        if len(week) >= MAX_VOICE_PER_7D:
            return Decision(False, "voice_weekly_cap")
    day = [t for t, _ in a.touches if now - t < timedelta(hours=24)]
    if len(day) >= MAX_ANY_PER_24H:
        return Decision(False, "daily_cap")
    return Decision(True, "ok")
