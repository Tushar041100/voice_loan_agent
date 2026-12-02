"""Intent/propensity + ladder policy. Heuristic logistic stand-in for a trained
GBM (features identical; swap in model.predict_proba)."""
from __future__ import annotations
import math
from datetime import datetime
from .models import Applicant, Stage, Channel

STAGE_VALUE = {Stage.ELIGIBILITY: 0.2, Stage.OFFER: 0.5, Stage.VERIFICATION: 0.75,
               Stage.KYC: 0.9, Stage.DISBURSAL: 1.0}
VOICE_COST_RS = 18     # illustrative per connected call
WA_COST_RS = 1.5
MARGIN_RS = 6000       # illustrative contribution per disbursed loan


def propensity(a: Applicant, now: datetime) -> float:
    """P(disburse | no further touch is NOT assumed; this is P(recover | touch))."""
    hrs = (now - a.last_active).total_seconds() / 3600
    z = (-2.0 + 2.2 * STAGE_VALUE[a.stage] + (a.bureau_score - 650) / 150
         - 0.04 * min(hrs, 72) - 0.5 * len(a.touches))
    return 1 / (1 + math.exp(-z))


def next_channel(a: Applicant, now: datetime) -> Channel:
    """Escalate in-app -> WhatsApp -> voice; voice only if expected value > cost."""
    p = propensity(a, now)
    done = {ch for _, ch in a.touches}
    if Channel.IN_APP not in done:
        return Channel.IN_APP
    if Channel.WHATSAPP not in done:
        return Channel.WHATSAPP if p * MARGIN_RS > WA_COST_RS else Channel.NONE
    if p * MARGIN_RS * 0.25 > VOICE_COST_RS:   # 0.25 = assumed incremental uplift of a call
        return Channel.VOICE
    return Channel.NONE
