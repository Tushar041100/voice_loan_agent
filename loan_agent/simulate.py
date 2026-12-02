"""Synthetic end-to-end run with a randomized holdout. ILLUSTRATIVE: the causal parameters
below are assumptions, so absolute lift is not a forecast; the point is the measurement logic
(incremental vs. naive attribution) and the pipeline wiring."""
from __future__ import annotations
import math, random
from datetime import datetime, timedelta
from .models import *
from .loan_system import LoanSystem
from .agent import VoiceAgent, MockLLM
from .orchestrator import Orchestrator

REPLIES = {
    Objection.RATE_EMI: ["The EMI is too high for me", "yes send it"],
    Objection.NEEDS_TIME: ["I am busy, call me tomorrow"],
    Objection.BANK_DATA_FEAR: ["I'm scared to share my bank statement", "ok send link"],
    Objection.TRUST: ["Is this a scam? any hidden fee?", "yes"],
    Objection.TECHNICAL: ["The app crashed, I am stuck"],
}
# assumed P(complete | outcome) added on top of organic return
UPLIFT = {"recovered_link": 0.16, "callback": 0.07, "handoff": 0.05}
LANGS = ["hi", "en", "ta", "te", "bn", "mr", "gu", "kn", "ml", "pa", "or"]


def make_applicant(rng: random.Random, i: int, now: datetime) -> Applicant:
    stage = rng.choices(list(Stage), weights=[.25, .3, .2, .2, .05])[0]
    return Applicant(
        id=f"A{i}", language=rng.choice(LANGS), stage=stage,
        requested_amount=rng.choice([50000, 100000, 200000, 300000]),
        tenure_months=rng.choice([12, 18, 24]), offered_rate_pa=rng.choice([14.0, 18.0, 24.0]),
        monthly_income=rng.choice([25000, 40000, 60000, 90000]),
        bureau_score=int(rng.gauss(700, 60)),
        consents=Consents(marketing_calls=rng.random() < .8, call_recording=rng.random() < .9,
                          whatsapp=rng.random() < .85, dnd_registered=rng.random() < .15),
        last_active=now - timedelta(hours=rng.uniform(0.5, 30)),
        true_objection=rng.choice(list(REPLIES)))


def organic_return(a: Applicant) -> float:
    return {"eligibility": .02, "offer": .04, "verification": .07, "kyc": .1, "disbursal": .2}[a.stage.value] \
        * (0.6 + (a.bureau_score - 600) / 300)


def run(n=20000, holdout=0.10, seed=7):
    rng = random.Random(seed)
    base = datetime(2026, 12, 2, 0, 0)
    sysm = LoanSystem()
    by_id: dict[str, Applicant] = {}
    orch = Orchestrator(VoiceAgent(MockLLM(), sysm),
                        holdout_fn=lambda a: hash_u(a.id) < holdout,
                        replies=lambda a: REPLIES[a.true_objection])
    grp = {"treat": [0, 0], "hold": [0, 0]}
    naive_called = [0, 0]; blocked: dict[str, int] = {}; chan = {}
    for i in range(n):
        now = base + timedelta(hours=rng.choice([8, 10, 12, 15, 18, 20, 22]))   # incl. out-of-window hours
        a = make_applicant(rng, i, now); by_id[a.id] = a
        a.last_active = now - timedelta(hours=rng.uniform(0.5, 30))
        acts = []
        for step in range(4):                      # ladder across successive ticks
            acts.append(orch.tick(a, now + timedelta(hours=2 * step)))
        held = any(x.gate == "holdout" for x in acts)
        p = organic_return(a)
        voice = [x for x in acts if x.channel == Channel.VOICE and x.gate == "ok"]
        if voice:
            p += UPLIFT.get(voice[-1].outcome, 0)
        if any(x.channel == Channel.WHATSAPP for x in acts): p += .01
        if held: p = organic_return(a)
        p = min(p, .95)
        done = rng.random() < p
        g = "hold" if held else "treat"
        grp[g][0] += done; grp[g][1] += 1
        if voice and not held:
            naive_called[0] += done; naive_called[1] += 1
        for x in acts:
            if x.gate.startswith("blocked"):
                blocked[x.gate] = blocked.get(x.gate, 0) + 1
            chan[x.channel.value] = chan.get(x.channel.value, 0) + 1
    (tc, tn), (hc, hn) = grp["treat"], grp["hold"]
    pt, ph = tc / tn, hc / hn
    se = math.sqrt(pt * (1 - pt) / tn + ph * (1 - ph) / hn)
    return {
        "n": n, "treat_rate": pt, "holdout_rate": ph, "lift_pp": (pt - ph) * 100,
        "ci95_pp": ((pt - ph - 1.96 * se) * 100, (pt - ph + 1.96 * se) * 100),
        "naive_called_conv": naive_called[0] / max(naive_called[1], 1),
        "blocked": blocked, "channels": chan, "audit_rows": len(orch.log),
        "tool_calls_logged": len(sysm.audit)}


def hash_u(s: str) -> float:
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF   # deterministic, sticky assignment


if __name__ == "__main__":
    r = run()
    print(f"treat {r['treat_rate']:.2%} | holdout {r['holdout_rate']:.2%} | incremental lift {r['lift_pp']:+.2f}pp "
          f"(95% CI {r['ci95_pp'][0]:+.2f}..{r['ci95_pp'][1]:+.2f})")
    print(f"naive 'converted after call' rate {r['naive_called_conv']:.2%} (overstates: includes organic returners)")
    print("gate blocks:", r["blocked"]); print("actions by channel:", r["channels"])
