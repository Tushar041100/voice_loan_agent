from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class Stage(str, Enum):
    ELIGIBILITY = "eligibility"
    OFFER = "offer"
    VERIFICATION = "verification"   # bank-data / Account Aggregator
    KYC = "kyc"
    DISBURSAL = "disbursal"


class Objection(str, Enum):
    RATE_EMI = "rate_emi"
    NEEDS_TIME = "needs_time"
    BANK_DATA_FEAR = "bank_data_fear"
    TRUST = "trust"
    TECHNICAL = "technical"
    UNKNOWN = "unknown"


class Channel(str, Enum):
    NONE = "none"
    IN_APP = "in_app"
    WHATSAPP = "whatsapp"
    VOICE = "voice"


@dataclass
class Consents:
    marketing_calls: bool = False      # explicit consent to be contacted
    call_recording: bool = False       # DPDP: recording needs consent
    whatsapp: bool = False
    dnd_registered: bool = False       # NDNC / TRAI preference


@dataclass
class Applicant:
    id: str
    language: str                      # ISO code, e.g. "hi", "ta"
    stage: Stage
    requested_amount: int
    tenure_months: int
    offered_rate_pa: float             # annual %, from system of record
    monthly_income: int
    bureau_score: int
    consents: Consents
    last_active: datetime
    touches: list[tuple[datetime, Channel]] = field(default_factory=list)
    true_objection: Objection = Objection.UNKNOWN   # hidden label, simulation only
