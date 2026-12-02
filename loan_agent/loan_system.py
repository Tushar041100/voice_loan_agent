"""Mock *system of record*. Every rate/EMI/fee the agent may speak comes from here.
In production this is the LOS/LMS API; the agent has no other source of numbers."""
from __future__ import annotations
from .models import Applicant

MIN_TENURE, MAX_TENURE = 6, 60
MAX_FOIR = 0.5            # fixed-obligation-to-income cap used for re-pricing eligibility
PROCESSING_FEE_PCT = 2.0
FORECLOSURE_POLICY = ("No foreclosure charges after 6 EMIs paid; 4% + GST on outstanding "
                      "principal before that.")  # illustrative


def emi(principal: float, rate_pa: float, months: int) -> int:
    r = rate_pa / 12 / 100
    if r == 0:
        return round(principal / months)
    f = (1 + r) ** months
    return round(principal * r * f / (f - 1))


class LoanSystem:
    def __init__(self):
        self.audit: list[dict] = []

    def _log(self, tool: str, args: dict, out: dict):
        self.audit.append({"tool": tool, "args": args, "out": out})
        return out

    def get_offer(self, a: Applicant) -> dict:
        return self._log("get_offer", {"id": a.id}, {
            "amount": a.requested_amount, "tenure_months": a.tenure_months,
            "rate_pa": a.offered_rate_pa,
            "emi": emi(a.requested_amount, a.offered_rate_pa, a.tenure_months),
            "processing_fee_pct": PROCESSING_FEE_PCT})

    def reprice(self, a: Applicant, tenure_months: int) -> dict:
        """Longer tenure => lower EMI, same rate. Refuses anything outside policy."""
        if not MIN_TENURE <= tenure_months <= MAX_TENURE:
            return self._log("reprice", {"tenure": tenure_months},
                             {"ok": False, "reason": "tenure_out_of_policy"})
        e = emi(a.requested_amount, a.offered_rate_pa, tenure_months)
        if e > MAX_FOIR * a.monthly_income:
            return self._log("reprice", {"tenure": tenure_months},
                             {"ok": False, "reason": "emi_exceeds_affordability"})
        total_interest = e * tenure_months - a.requested_amount
        return self._log("reprice", {"tenure": tenure_months}, {
            "ok": True, "tenure_months": tenure_months, "rate_pa": a.offered_rate_pa,
            "emi": e, "total_interest": total_interest})

    def key_fact_statement(self, a: Applicant) -> dict:
        o = self.get_offer(a)
        apr = a.offered_rate_pa + PROCESSING_FEE_PCT / (a.tenure_months / 12)  # simplified APR
        return self._log("kfs", {"id": a.id}, {
            "apr_pct": round(apr, 2), "rate_pa": o["rate_pa"], "emi": o["emi"],
            "processing_fee_pct": PROCESSING_FEE_PCT,
            "kfs_url": f"https://example-nbfc.in/kfs/{a.id}"})

    def foreclosure_policy(self) -> dict:
        return self._log("foreclosure_policy", {}, {"text": FORECLOSURE_POLICY})

    def explain_aa(self) -> dict:
        return self._log("explain_aa", {}, {"text": (
            "Account Aggregator is RBI-regulated. You approve each data request on your bank's "
            "app, we get read-only statements for 6 months, and you can revoke consent anytime.")})

    def deep_link(self, a: Applicant) -> dict:
        return self._log("deep_link", {"id": a.id}, {
            "url": f"https://example-nbfc.in/resume/{a.id}?step={a.stage.value}"})

    def schedule_callback(self, a: Applicant, when: str) -> dict:
        return self._log("schedule_callback", {"when": when}, {"ok": True, "when": when})

    def transfer_to_human(self, a: Applicant, reason: str) -> dict:
        return self._log("transfer_to_human", {"reason": reason}, {"ok": True, "reason": reason})
