"""
llm_arbiter.py
==============
LLM-based Fraud Decision Arbiter using Google Gemini.

Architecture:
  1. Gating Condition: Only invoked if Heuristic Engine flags a rule OR
     ML Model produces an elevated fraud/anomaly score.
  2. Context Fusion: Synthesizes transaction data, user baseline habits,
     triggered heuristic rules, and ML probability scores.
  3. Risk Assessment: Categorizes risk into LOW, MEDIUM, HIGH, CRITICAL.
  4. Adaptive Authentication / Action:
     - LOW: Soft verification via OTP (SMS/Email).
     - MEDIUM: Interactive verification via App Push / Biometrics on trusted device.
     - HIGH / CRITICAL: Immediate Hard Block + detailed reasoning.
  5. Explainability: Generates both customer-facing messages and analyst forensic notes.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel, Field

# ===========================================================================
# 🔑 GEMINI API KEY CONFIGURATION
# ===========================================================================
# Paste your Gemini API key directly below:
GEMINI_API_KEY: str = ""

# Gemini Model selection (Gemini 1.5 Flash / 2.0 Flash are fast and ideal for latency)
GEMINI_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"


def get_gemini_api_key() -> str:
    """Returns the configured Gemini API key (from constant or environment)."""
    if GEMINI_API_KEY and GEMINI_API_KEY.strip() and not GEMINI_API_KEY.startswith("YOUR_"):
        return GEMINI_API_KEY.strip()
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key and not env_key.startswith("YOUR_"):
        return env_key
    return ""


class LLMDecisionResult(BaseModel):
    triggered: bool = False
    riskLevel: str = "LOW"  # LOW, MEDIUM, HIGH, CRITICAL
    finalDecision: str = "ALLOW"  # ALLOW, STEP_UP_AUTH, BLOCK
    authMechanism: Optional[str] = "NONE"  # NONE, OTP_SMS, APP_PUSH_VERIFICATION, BIOMETRIC_CHECK, HARD_BLOCK
    reasoning: str = ""
    userFacingMessage: str = ""
    investigatorNotes: str = ""
    confidenceScore: float = 1.0
    modelUsed: Optional[str] = None
    fallbackUsed: bool = False
    latencyMs: float = 0.0


def should_trigger_llm(
    alert_result: Any,
    model_result: Dict[str, Any],
) -> bool:
    """
    Evaluates whether the LLM Arbiter should be invoked.
    Triggers ONLY if:
      - Any heuristic rule is triggered OR decision != 'ALLOW'
      - ML model flags fraud prediction OR fraudScore >= 35.0 OR anomalyScore >= 70.0
    """
    alerts = getattr(alert_result, "alerts", [])
    decision = getattr(alert_result, "decision", "ALLOW")
    has_heuristic_flag = len(alerts) > 0 or decision != "ALLOW"

    fraud_score = float(model_result.get("fraudScore") or 0.0)
    anomaly_score = float(model_result.get("anomalyScore") or 0.0)
    is_fraud_pred = bool(model_result.get("isFraudPrediction", False))

    is_ml_flag = is_fraud_pred or fraud_score >= 35.0 or anomaly_score >= 70.0

    return bool(has_heuristic_flag or is_ml_flag)


def _build_prompt_payload(
    txn: Dict[str, Any],
    profile: Dict[str, Any],
    features: Dict[str, Any],
    alert_result: Any,
    model_result: Dict[str, Any],
) -> str:
    """Formats transaction and behavioral context into structured JSON for the prompt."""
    alerts_summary = [
        {
            "ruleId": getattr(a, "ruleId", ""),
            "ruleName": getattr(a, "ruleName", ""),
            "category": getattr(a, "category", ""),
            "severity": getattr(a, "severity", ""),
            "action": getattr(a, "action", ""),
            "reason": getattr(a, "reason", ""),
        }
        for a in getattr(alert_result, "alerts", [])
    ]

    context = {
        "currentTransaction": {
            "transactionId": txn.get("transactionId"),
            "userId": txn.get("userId") or txn.get("nameOrig"),
            "type": txn.get("type"),
            "amount": float(txn.get("amount", 0.0)),
            "senderAccount": txn.get("nameOrig"),
            "senderOldBalance": float(txn.get("oldbalanceOrg", 0.0)),
            "recipientAccount": txn.get("nameDest"),
            "deviceId": txn.get("deviceId"),
            "ipAddress": txn.get("ipAddress"),
            "channel": txn.get("channel"),
            "geoCoordinates": {"lat": txn.get("geoLat"), "lon": txn.get("geoLon")},
        },
        "userHistoricalBaseline": {
            "totalPriorTransactions": profile.get("totalTxnCount", 0),
            "accountAgeDays": profile.get("accountAgeDays", 0),
            "coldStart": profile.get("coldStart", True),
            "medianHistoricalAmount": profile.get("amountStats", {}).get("median") if profile.get("amountStats") else None,
            "iqrUpperFence": profile.get("amountStats", {}).get("outlierBoundHigh") if profile.get("amountStats") else None,
            "isAmountOutlier": profile.get("isAmountOutlier"),
            "velocity1hTxnCount": profile.get("txnCount1h", 0),
            "velocity1hAmountSum": profile.get("amountSum1h", 0.0),
            "velocity24hTxnCount": profile.get("txnCount24h", 0),
            "knownDevicesCount": len(profile.get("deviceIds", [])),
            "isNewDevice": txn.get("deviceId") not in profile.get("deviceIds", []) if profile.get("deviceIds") else True,
            "impliedTravelSpeedKmh": profile.get("impliedTravelSpeedKmh"),
            "isImpossibleTravel": profile.get("isImpossibleTravel", False),
        },
        "signals": {
            "heuristicEngine": {
                "decision": getattr(alert_result, "decision", "ALLOW"),
                "manualAlertScore": getattr(alert_result, "manualAlertScore", 0),
                "highestSeverity": getattr(alert_result, "highestSeverity", "NONE"),
                "triggeredAlerts": alerts_summary,
            },
            "machineLearningModel": {
                "modelAvailable": model_result.get("modelAvailable", False),
                "fraudScore": model_result.get("fraudScore"),
                "anomalyScore": model_result.get("anomalyScore"),
                "modelThreshold": model_result.get("modelThreshold"),
                "isFraudPrediction": model_result.get("isFraudPrediction"),
            },
        },
    }

    prompt = f"""You are an expert AI Financial Fraud Risk Arbiter for a real-time payment gateway.
Your task is to analyze the transaction details, user historical baseline, heuristic rule triggers, and machine learning scores provided below, and output an authoritative risk assessment and authentication directive.

### TRANSACTION AND RISK CONTEXT:
{json.dumps(context, indent=2)}

### DECISION POLICY & RULES:
1. **Risk Level Assignment**:
   - `LOW`: Slight deviation (e.g. slightly higher amount, or new channel) with strong historical account balance and normal speed/device signals.
   - `MEDIUM`: Moderate anomaly (e.g. new device OR new beneficiary with moderate amount) requiring customer confirmation.
   - `HIGH`: Severe risk (e.g. rapid velocity draining, new device + outlier amount, or ML fraudScore > 75%).
   - `CRITICAL`: Catastrophic risk (e.g. impossible travel speed > 800 km/h, full balance liquidation on new device, zero-balance debits, device fraud ring).

2. **Action & Auth Mechanism**:
   - If Risk is `LOW`: `finalDecision` = "STEP_UP_AUTH", `authMechanism` = "OTP_SMS" (Send OTP to registered phone).
   - If Risk is `MEDIUM`: `finalDecision` = "STEP_UP_AUTH", `authMechanism` = "APP_PUSH_VERIFICATION" (Send push notification / biometric prompt to primary trusted device asking "Did you initiate this?").
   - If Risk is `HIGH` or `CRITICAL`: `finalDecision` = "BLOCK", `authMechanism` = "HARD_BLOCK" (Decline transaction immediately).
   - If context proves the transaction is safe (e.g. false positive): `finalDecision` = "ALLOW", `authMechanism` = "NONE".

3. **SAFETY GUARDRAIL (CRITICAL)**:
   - If the Heuristic Engine triggered a `CRITICAL` severity rule (e.g., Impossible Travel, Full Balance Drain on New Device, Zero Balance Drain), you MUST output `finalDecision`: "BLOCK" and `riskLevel`: "CRITICAL" or "HIGH". You CANNOT downgrade hard critical security violations to ALLOW.

### REQUIRED OUTPUT FORMAT:
You MUST reply with ONLY a valid JSON object matching this schema (no markdown fences, no extra text):
{{
  "riskLevel": "LOW | MEDIUM | HIGH | CRITICAL",
  "finalDecision": "ALLOW | STEP_UP_AUTH | BLOCK",
  "authMechanism": "NONE | OTP_SMS | APP_PUSH_VERIFICATION | BIOMETRIC_CHECK | HARD_BLOCK",
  "reasoning": "Clear 1-2 sentence analytical explanation synthesizing the behavioral anomalies and risk indicators.",
  "userFacingMessage": "Clear, customer-friendly message explaining the status or action required.",
  "investigatorNotes": "Technical forensic notes with specific metrics (deviations, speeds, scores) for bank fraud analysts.",
  "confidenceScore": 0.95
}}"""
    return prompt


def _generate_fallback_response(
    alert_result: Any,
    model_result: Dict[str, Any],
    reason_prefix: str = "",
) -> LLMDecisionResult:
    """Deterministic fallback decision when Gemini API key is missing or API call fails."""
    decision = getattr(alert_result, "decision", "ALLOW")
    highest_sev = getattr(alert_result, "highestSeverity", "NONE")
    alerts = getattr(alert_result, "alerts", [])
    fraud_score = float(model_result.get("fraudScore") or 0.0)
    anomaly_score = float(model_result.get("anomalyScore") or 0.0)

    if decision == "BLOCK" or highest_sev == "CRITICAL" or fraud_score >= 80.0:
        risk_level = "CRITICAL" if highest_sev == "CRITICAL" else "HIGH"
        final_decision = "BLOCK"
        auth_mech = "HARD_BLOCK"
        user_msg = "Transaction declined due to critical security risk. Please contact customer support."
        investigator_notes = f"Auto-blocked by fallback policy. Highest rule severity: {highest_sev}, ML FraudScore: {fraud_score:.1f}%."
    elif decision == "REVIEW" or highest_sev in ("HIGH", "MEDIUM") or fraud_score >= 40.0 or anomaly_score >= 70.0:
        if highest_sev == "HIGH" or fraud_score >= 60.0:
            risk_level = "HIGH"
            final_decision = "BLOCK"
            auth_mech = "HARD_BLOCK"
            user_msg = "Transaction held for security verification. Please verify your identity."
            investigator_notes = f"Elevated risk detected. Rule severity: {highest_sev}, FraudScore: {fraud_score:.1f}%."
        else:
            risk_level = "MEDIUM"
            final_decision = "STEP_UP_AUTH"
            auth_mech = "APP_PUSH_VERIFICATION"
            user_msg = "Security verification required. Please approve the push notification sent to your registered device."
            investigator_notes = f"Moderate risk detected. AnomalyScore: {anomaly_score:.1f}%, Rule count: {len(alerts)}."
    else:
        risk_level = "LOW"
        final_decision = "STEP_UP_AUTH"
        auth_mech = "OTP_SMS"
        user_msg = "Please enter the one-time passcode sent to your registered mobile number."
        investigator_notes = "Minor anomaly detected; soft OTP step-up verification initiated."

    rule_names = [getattr(a, "ruleName", "") for a in alerts if getattr(a, "ruleName", "")]
    reason_details = f"Triggered rules: {', '.join(rule_names)}." if rule_names else f"ML Fraud Score: {fraud_score:.1f}%."

    reasoning = (
        f"{reason_prefix}Assessed as {risk_level} risk. {reason_details} Directing action to {final_decision} ({auth_mech})."
    )

    return LLMDecisionResult(
        triggered=True,
        riskLevel=risk_level,
        finalDecision=final_decision,
        authMechanism=auth_mech,
        reasoning=reasoning,
        userFacingMessage=user_msg,
        investigatorNotes=investigator_notes,
        confidenceScore=0.90,
        modelUsed="deterministic-fallback",
        fallbackUsed=True,
    )


class LLMArbiter:
    """Orchestrates LLM-based risk arbitration using Google Gemini."""

    @classmethod
    def evaluate(
        cls,
        txn: Dict[str, Any],
        profile: Dict[str, Any],
        features: Dict[str, Any],
        alert_result: Any,
        model_result: Dict[str, Any],
    ) -> LLMDecisionResult:
        """
        Main entrypoint: Evaluates transaction through Gemini LLM if flagged.
        If not flagged, returns triggered=False (Instant clean approval).
        """
        # Step 1: Check gating condition
        if not should_trigger_llm(alert_result, model_result):
            return LLMDecisionResult(
                triggered=False,
                riskLevel="NONE",
                finalDecision="ALLOW",
                authMechanism="NONE",
                reasoning="Transaction cleared Tier-1 pre-screening with no heuristic or ML anomalies.",
                userFacingMessage="Transaction approved successfully.",
                investigatorNotes="Clean transaction; bypassed LLM arbiter.",
                confidenceScore=1.0,
                modelUsed=None,
                fallbackUsed=False,
                latencyMs=0.0,
            )

        start_time = time.time()
        api_key = get_gemini_api_key()

        # Step 2: Handle missing API key with smart deterministic fallback
        if not api_key:
            res = _generate_fallback_response(
                alert_result,
                model_result,
                reason_prefix="[Demo/Fallback Mode - Enter Gemini API Key in llm_arbiter.py for live AI reasoning] ",
            )
            res.latencyMs = round((time.time() - start_time) * 1000, 2)
            return res

        # Step 3: Call Google Gemini REST API
        prompt = _build_prompt_payload(txn, profile, features, alert_result, model_result)
        headers = {"Content-Type": "application/json"}
        request_body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        try:
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    f"{GEMINI_API_URL}?key={api_key}",
                    headers=headers,
                    json=request_body,
                )

            latency = round((time.time() - start_time) * 1000, 2)

            if response.status_code != 200:
                print(f"Gemini API error ({response.status_code}): {response.text}")
                res = _generate_fallback_response(
                    alert_result,
                    model_result,
                    reason_prefix=f"[Gemini API returned {response.status_code}, using fallback] ",
                )
                res.latencyMs = latency
                return res

            response_data = response.json()
            candidates = response_data.get("candidates", [])
            if not candidates:
                res = _generate_fallback_response(alert_result, model_result)
                res.latencyMs = latency
                return res

            content_text = (
                candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            )
            parsed = json.loads(content_text)

            # Enforce Critical Safety Floor
            highest_sev = getattr(alert_result, "highestSeverity", "NONE")
            if highest_sev == "CRITICAL":
                parsed["finalDecision"] = "BLOCK"
                parsed["authMechanism"] = "HARD_BLOCK"
                if parsed.get("riskLevel") not in ("CRITICAL", "HIGH"):
                    parsed["riskLevel"] = "CRITICAL"

            return LLMDecisionResult(
                triggered=True,
                riskLevel=parsed.get("riskLevel", "HIGH"),
                finalDecision=parsed.get("finalDecision", "BLOCK"),
                authMechanism=parsed.get("authMechanism", "HARD_BLOCK"),
                reasoning=parsed.get("reasoning", "Elevated risk detected by Gemini LLM Arbiter."),
                userFacingMessage=parsed.get("userFacingMessage", "Security check required."),
                investigatorNotes=parsed.get("investigatorNotes", "LLM synthesized risk factors."),
                confidenceScore=float(parsed.get("confidenceScore", 0.95)),
                modelUsed=GEMINI_MODEL,
                fallbackUsed=False,
                latencyMs=latency,
            )

        except Exception as e:
            print(f"Exception calling Gemini LLM: {e}")
            latency = round((time.time() - start_time) * 1000, 2)
            res = _generate_fallback_response(
                alert_result,
                model_result,
                reason_prefix=f"[Gemini connection error: {str(e)[:50]}, using fallback] ",
            )
            res.latencyMs = latency
            return res
