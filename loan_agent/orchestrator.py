"""SENSE -> SCORE -> GATE -> CALL -> RECOVER. Sequencing logic only; specialists are tools."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from .models import Applicant, Channel
from . import compliance, scoring
from .agent import VoiceAgent

IDLE_THRESHOLD = {"eligibility": 30, "offer": 20, "verification": 15, "kyc": 15, "disbursal": 10}  # minutes


@dataclass
class Action:
    applicant_id: str
    channel: Channel
    gate: str
    outcome: str = ""


class Orchestrator:
    def __init__(self, agent: VoiceAgent, holdout_fn=None, replies=None):
        self.agent, self.holdout_fn, self.replies = agent, holdout_fn, replies or (lambda a: [])
        self.log: list[Action] = []        # append-only decision log (-> audit store)

    def sense(self, a: Applicant, now: datetime) -> bool:
        idle = (now - a.last_active) >= timedelta(minutes=IDLE_THRESHOLD[a.stage.value])
        return idle

    def tick(self, a: Applicant, now: datetime) -> Action:
        if not self.sense(a, now):
            return self._rec(a, Channel.NONE, "not_dropped")
        if self.holdout_fn and self.holdout_fn(a):                 # randomized control: no touch
            return self._rec(a, Channel.NONE, "holdout")
        ch = scoring.next_channel(a, now)                          # SCORE
        if ch == Channel.NONE:
            return self._rec(a, ch, "score_below_cost")
        d = compliance.check(a, ch, now)                           # GATE (fail-closed)
        if not d.allowed:
            return self._rec(a, Channel.NONE, f"blocked:{d.reason}")
        act = self._rec(a, ch, "ok")
        a.touches.append((now, ch))
        if ch == Channel.VOICE:                                    # CALL + RECOVER
            r = self.agent.run(a, self.replies(a))
            act.outcome = r.outcome
        return act

    def _rec(self, a, ch, gate):
        act = Action(a.id, ch, gate)
        self.log.append(act)
        return act
