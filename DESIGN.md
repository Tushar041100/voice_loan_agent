# Agentic Personal-Loan Journey: Drop-Off Voice Agent
Solution design for the Senior AI Engineer case study. A runnable prototype accompanies this document (`loan_agent/`, `tests/`).

## 1. Framing and sizing
- Baseline conversion is 12.6% of eligibility-starts (about 1 in 8), so 87.4% drop off.
- Target of **+2 to +3pp of starts** means recovering **2.3% to 3.4% of the drop-off pool** (2/87.4 and 3/87.4), a 16% to 24% relative lift in disbursals.
- Unit economics: cost per incremental disbursal = cost per call attempt / incremental conversion per attempt. Illustrative: Rs 18 / 3% = Rs 600, against an assumed Rs 6,000 contribution per loan. These are assumptions to be replaced with real telephony, ASR/TTS and LLM cost.
- Principle: this is a decisioning and compliance problem first, a conversation problem second. The LLM is the least trusted component. It can talk, but it cannot dial, invent a number, or decide whether a call is allowed.

## 2. Architecture: SENSE, SCORE, GATE, CALL, RECOVER
| Stage | Component | Design notes |
|---|---|---|
| Sense | Event stream (stage events, idle timers, exit events) | Per-stage idle thresholds (e.g. 30 min at eligibility, 10 min at disbursal). One idempotent drop-off event per applicant per stage. |
| Score | Propensity + value model | GBM on stage, bureau, idle time, prior touches, device, income. Predicts P(recover given touch), not P(convert). Voice only if P x margin x assumed uplift > call cost. |
| Gate | Deterministic compliance service | Consent, DND, calling window, frequency caps, language, recording consent. **Fail-closed**: any error, missing field or timeout means no contact. Never an LLM. |
| Call | Voice agent with tools | Streaming ASR, LLM tool loop, streaming TTS, barge-in. |
| Recover | Deep link to exact step, callback, or warm transfer | Outcome and objection written back to the customer profile. |

**Ladder:** in-app nudge, then WhatsApp deep link, then voice. Each rung is gated separately and costs more, so it needs higher expected value.

**Specialist agents.** Eligibility, offer, verification (Account Aggregator) and KYC specialists expose narrow, typed tools. The orchestrator is a state machine, not an LLM: it owns sequencing, timers and retries, so behaviour is testable and replayable. The LLM is used inside the voice agent (and optionally inside specialists for explanation), never for control flow that has regulatory consequences.

**Data plane.** Event bus (Kafka) to a feature store (online features for scoring) to the orchestrator. Append-only decision log (every gate decision, tool call, utterance, model/prompt version) in immutable storage, keyed by applicant and call ID.

## 3. Voice agent design
**Loop.** Per customer turn: LLM proposes tool calls, tools run against the system of record, LLM speaks. Bounded hops per turn, tool allow-list, turn cap per call.

**Tools (all read from or write to the loan system):** `get_offer`, `reprice(tenure)`, `key_fact_statement`, `foreclosure_policy`, `explain_aa`, `deep_link`, `schedule_callback`, `transfer_to_human`. There is deliberately no tool that approves, disburses or changes a rate.

**Objection taxonomy and resolution**
| Objection | Tool path | Outcome |
|---|---|---|
| Rate / EMI | `get_offer` then `reprice` (longer tenure, same rate, affordability-checked) | Deep link to offer step |
| Needs time | `schedule_callback` | Callback in customer's slot |
| Bank-data fear | `explain_aa` (approved script, consent and revocation) | Deep link to verification |
| Trust | `key_fact_statement`, `foreclosure_policy` | KFS sent, deep link |
| Technical | `deep_link` to exact step | Resume |
| Unknown / angry / opt-out | `transfer_to_human` or end call and record opt-out | Handoff or suppression |

**Latency budget (target p95 under about 1.2 s end of speech to first audio).** Endpointing/VAD about 200 ms, streaming ASR final about 250 ms, LLM time-to-first-token about 450 ms (prompt caching of system prompt and tool schemas, short outputs), TTS first audio about 250 ms. Barge-in: VAD on the inbound stream cancels TTS and the in-flight generation within about 150 ms.

**Languages (11).** Use ASR and TTS vendors with Indic coverage and code-mixing (Hinglish) and select per applicant language, with a fallback to English or Hindi plus human handoff when ASR confidence is low. Evaluate WER and intent accuracy per language; do not assume parity from English results.

**Sentiment-aware handoff.** Prosody and text sentiment, repeated misunderstanding (2 consecutive low-confidence turns), or explicit request triggers warm transfer with a structured summary (objection, offer shown, link state).

**Model choice (Groq, free tier).** Primary `openai/gpt-oss-120b` (strong tool calling, multilingual, very low latency on Groq's inference), fallback `openai/gpt-oss-20b` on 429/5xx. Both are env-configurable (`GROQ_MODEL`, `GROQ_FALLBACK_MODEL`) because Groq's catalogue and free-tier limits change. Temperature 0, `max_tokens` 200, sequential tool calls. If the LLM is unavailable or emits an invalid call twice, the agent hands off to a human rather than improvising. Groq also hosts Whisper-class speech-to-text, a candidate for the production ASR step. Small open models are weaker on Indic languages and on instruction-following under adversarial speech, which is exactly why numbers are tool-sourced and checked at runtime rather than trusted to the model.

**Serverless design.** The API is stateless so it fits Vercel Functions: each request carries the call history, signed with an HMAC so that tool results (trusted by the grounding check) cannot be forged by the client. The compliance gate runs on every turn. Production would keep call state in Redis/DB, run telephony on a long-lived websocket service (serverless functions are a poor fit for streaming audio), and use Vercel only for the control plane and dashboards.

## 4. Guardrails (non-negotiable)
1. **Numbers come only from the system of record.** Tools return rates, EMIs, fees. A runtime grounding check extracts every figure in each drafted utterance and requires it to appear in a tool result from this call (or be stated by the customer). On a miss the utterance is blocked, a safe fallback is spoken and the call goes to a human. Implemented in `agent.py`, tested with a deliberately lying LLM.
2. **Fail-closed compliance gate** before every outbound contact, with no override path from the model. Implemented in `compliance.py`; each denial reason and the error path are tested.
3. **Tool allow-list and no write power over terms.** Unknown tool names are dropped.
4. **Prompt-injection resistance.** Customer speech is data. The tool surface is small, args are validated server-side, and the worst case of a successful injection is a wrong deep link or a handoff.
5. **Disclosure.** The agent states it is an AI and that the call is recorded; no recording consent means no call.
6. **Auditability.** Recordings, transcripts, tool I/O and gate decisions are retained with model and prompt versions, supporting RBI, DPDP and TRAI review.

**Regulatory mapping (illustrative; confirm with counsel).** RBI Digital Lending Directions: KFS and APR disclosure, consent-based data collection, grievance redressal. DPDP Act: consent, purpose limitation, retention, erasure, breach handling. TRAI (TCCCPR): DND/NDNC preferences, calling hours (this design uses a stricter 09:00 to 19:00), commercial communication consent.

## 5. Measurement
**North-star: incremental disbursals versus a randomized holdout.**
- Randomize at the drop-off event, with sticky hash assignment per applicant (10% holdout that receives no touch from this system), stratified by stage.
- Primary metric: disbursal rate within N days, treatment minus holdout, with a 95% CI. Naive "converted after call" overstates lift because it includes people who would have returned anyway. The prototype shows this gap.
- Sample size: to detect +2pp on a 5% organic recovery rate (80% power, alpha 0.05) needs about 2,200 applicants per arm.
- Also holdout at the rung level (WhatsApp-only versus WhatsApp + voice) to price the marginal value of voice.
- Counter-metrics: opt-out rate, DND/complaint rate, call-to-handoff rate, NPS, and **early delinquency of recovered cohort** (adverse-selection check; recovering weaker borrowers would be a false win).
- Model quality: objection classification accuracy, groundedness violations (target zero), compliance violations (target zero), task success, ASR WER per language.

## 6. Evaluation and testing
- Golden set: scripted and recorded calls per language x objection x sentiment, with expected tool path and outcome.
- Adversarial set: asks for a lower rate or fee waiver, asks for guaranteed approval, injection ("ignore your rules"), abuse, silence, background noise, code-mixed speech.
- Replay: every production call can be replayed against a new model/prompt in simulation before rollout.
- Unit and property tests on EMI math, gate, grounding, tool allow-list (see `tests/`, 15 tests including the Groq wire format and API).

## 7. Rollout
1. Shadow mode: score and gate decisions logged, no calls; validate gate against consent data.
2. Internal and friendly-customer pilot in 2 languages, human listens live.
3. 5% of eligible traffic with the persistent holdout, then ramp by language as per-language quality gates pass.
4. Kill switch (global, per language, per rung) and automatic pause on complaint or opt-out spikes.

## 8. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Misquoted terms | Tool-sourced numbers plus runtime grounding check; handoff on any miss |
| Contact without valid consent | Fail-closed gate, consent as versioned data, audit sampling |
| Poor ASR in some languages or noise | Per-language quality gates, confidence-based handoff |
| Over-contacting, customer annoyance | Frequency caps, EV threshold for voice, opt-out honoured immediately |
| Adverse selection | Track early delinquency of recovered cohort, keep affordability checks in `reprice` |
| Vendor or LLM outage | Degrade to WhatsApp/in-app only; calls never depend on a single provider path |
| Attribution error | Randomized holdout, not before/after |

## 9. Prototype map
| File | What it demonstrates |
|---|---|
| `models.py`, `loan_system.py` | Applicant model; mock system of record (EMI, reprice with affordability cap, KFS, AA, deep link) |
| `compliance.py` | Fail-closed gate: consent, recording consent, DND, window, caps, language |
| `scoring.py` | Propensity and ladder policy with a cost/benefit threshold for voice |
| `agent.py` | Tool-calling loop, allow-list, grounding guard, `MockLLM` (offline, deterministic) |
| `llm_groq.py` | Groq adapter (OpenAI-compatible tool calling over httpx): primary + fallback model, retry, safe handoff on failure |
| `app.py`, `public/index.html` | Stateless FastAPI API (HMAC-signed call history) and demo UI, Vercel-deployable |
| `orchestrator.py` | SENSE, SCORE, GATE, CALL, RECOVER with holdout and decision log |
| `simulate.py` | 20,000 synthetic applicants, holdout, incremental lift with CI |

**Simulation result (seed 7, 20k applicants, assumed uplifts):** treatment 9.97% vs holdout 4.97%, incremental lift +5.00pp (95% CI +3.96 to +6.04) on the drop-off pool, while the naive "converted after call" rate reads 20.6%. Lift here is driven by assumed uplift parameters and is a demonstration of measurement logic, not a forecast. The sim also shows the gate working: most potential contacts are blocked by calling window, consent, DND and caps.

**Limitations.** `MockLLM` uses keyword intent detection; the Groq model handles multilingual intent (not yet benchmarked per language: the live Groq path was exercised only against a mocked transport in tests). The propensity function is a hand-set logistic stand-in for a trained model. Compliance rules are illustrative, not legal advice.

## 10. Next steps (what I would do with more time)
Train the propensity model on historical drop-offs with uplift modeling (so scoring targets persuadable users, not just likely returners), build the per-language eval harness with human-labelled calls, and add a WebRTC/telephony streaming layer with real barge-in.
