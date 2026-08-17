"""
alerts.py
=========
Heuristic Rule Engine & Manual Fraud Alerting system.
Evaluates deterministic risk rules before / alongside ML scoring,
generating structured alerts with recommended operational actions:
  - ALLOW: No alarming signals detected
  - REVIEW: Elevated risk, routing to manual fraud investigation queue
  - BLOCK: Critical threat detected, immediate pre-authorization rejection

Alert Categories:
  1. DEVICE_LOCATION: Impossible travel speed, shared device farms.
  2. VELOCITY: Transaction frequency surges, rapid volume draining.
  3. DEVICE_AMOUNT: Outlier amounts on unrecognized devices.
  4. DESTINATION: High-value transfers to brand-new beneficiaries.
  5. BALANCE_INTEGRITY: Zero balance transfers, full account liquidation.
  6. COLD_START: Extreme exposure on fresh, unverified accounts.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class FraudAlert(BaseModel):
    ruleId: str
    ruleName: str
    category: str
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    action: str    # ALLOW, REVIEW, BLOCK
    reason: str
    details: Dict[str, Any] = {}


class AlertEngineResult(BaseModel):
    decision: str  # ALLOW, REVIEW, BLOCK
    manualAlertScore: int  # 0 to 100
    highestSeverity: str
    alertCount: int
    alerts: List[FraudAlert]


class AlertEngine:
    """Evaluates manual heuristic rules against transaction, profile, and engineered features."""

    SEVERITY_WEIGHTS = {
        "LOW": 10,
        "MEDIUM": 25,
        "HIGH": 50,
        "CRITICAL": 100,
    }

    SEVERITY_HIERARCHY = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

    @classmethod
    def evaluate(
        cls,
        txn: Dict[str, Any],
        profile: Dict[str, Any],
        features: Dict[str, Any],
    ) -> AlertEngineResult:
        alerts: List[FraudAlert] = []

        txn_f = features.get("transactionFeatures", {})
        user_f = features.get("userBehaviorFeatures", {})
        dev_f = features.get("deviceBehaviorFeatures", {})

        amount = float(txn_f.get("amount", 0.0))
        old_balance = float(txn_f.get("old_balance_org", 0.0))
        txn_type = str(txn.get("type", "PAYMENT")).upper()
        is_high_risk_type = bool(txn_f.get("is_high_risk_type", 0))
        device_id = txn.get("deviceId")
        name_dest = txn.get("nameDest")

        # Velocity features
        vel_f = user_f.get("velocity", {})
        txn_count_1h = int(vel_f.get("txn_count_1h", 0))
        amount_sum_1h = float(vel_f.get("amount_sum_1h", 0.0))

        # History features
        hist_f = user_f.get("history", {})
        cold_start = bool(hist_f.get("cold_start", 0))
        is_amount_outlier = bool(hist_f.get("is_amount_outlier", 0))
        amount_stats = profile.get("amountStats") or {}
        iqr_high = amount_stats.get("outlierBoundHigh", 0.0)

        # Destination features
        dest_f = user_f.get("destinations", {})
        is_new_dest = bool(dest_f.get("is_new_destination", 0))

        # Device features
        is_new_device = bool(dev_f.get("is_new_device", 0))
        is_impossible_travel = bool(dev_f.get("is_impossible_travel", 0))
        geo_dist_km = float(dev_f.get("geo_distance_km", 0.0))
        implied_speed = float(dev_f.get("implied_speed_kmh", 0.0))
        device_user_count = int(dev_f.get("device_user_count", 0))

        # -------------------------------------------------------------------
        # RULE 1: Impossible Travel Velocity (Geo-Location Jump)
        # -------------------------------------------------------------------
        if is_impossible_travel:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_GEO_001",
                    ruleName="Impossible Travel Velocity",
                    category="DEVICE_LOCATION",
                    severity="CRITICAL",
                    action="BLOCK",
                    reason=(
                        f"Physical distance of {geo_dist_km:.1f} km from previous location implies "
                        f"travel speed of {implied_speed:.1f} km/h, which is physically impossible."
                    ),
                    details={"geoDistanceKm": geo_dist_km, "impliedSpeedKmh": implied_speed},
                )
            )

        # -------------------------------------------------------------------
        # RULE 2: Full Balance Drain from Unrecognized Device
        # -------------------------------------------------------------------
        if (
            is_new_device
            and txn_f.get("is_full_balance_drain", 0) == 1
            and is_high_risk_type
        ):
            alerts.append(
                FraudAlert(
                    ruleId="RULE_DEV_002",
                    ruleName="Full Balance Drain on New Device",
                    category="DEVICE_BALANCE",
                    severity="CRITICAL",
                    action="BLOCK",
                    reason=(
                        f"Entire account balance (${old_balance:,.2f}) is being drained "
                        f"via {txn_type} from an unrecognized device ({device_id or 'unknown'})."
                    ),
                    details={
                        "amount": amount,
                        "oldBalance": old_balance,
                        "deviceId": device_id,
                        "type": txn_type,
                    },
                )
            )

        # -------------------------------------------------------------------
        # RULE 3: Zero Initial Balance Transaction Attempt
        # -------------------------------------------------------------------
        if old_balance == 0.0 and amount > 0.0 and txn_type in ("TRANSFER", "CASH_OUT", "DEBIT"):
            alerts.append(
                FraudAlert(
                    ruleId="RULE_BAL_001",
                    ruleName="Zero Balance Account Drain Attempt",
                    category="BALANCE_INTEGRITY",
                    severity="CRITICAL",
                    action="BLOCK",
                    reason=f"Account holds $0.00 balance but attempted a {txn_type} of ${amount:,.2f}.",
                    details={"amount": amount, "oldBalance": old_balance, "type": txn_type},
                )
            )

        # -------------------------------------------------------------------
        # RULE 4: Rapid Velocity Surge (Frequency)
        # -------------------------------------------------------------------
        if (txn_count_1h + 1) >= 5:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_VEL_001",
                    ruleName="Rapid Transaction Velocity",
                    category="VELOCITY",
                    severity="HIGH",
                    action="REVIEW",
                    reason=(
                        f"Account initiated {txn_count_1h + 1} transactions within 1 hour "
                        f"(exceeds safety threshold of 5)."
                    ),
                    details={"txnCount1h": txn_count_1h + 1},
                )
            )

        # -------------------------------------------------------------------
        # RULE 5: High Amount Velocity Surge
        # -------------------------------------------------------------------
        if (amount_sum_1h + amount) >= 50000.0 and (txn_count_1h + 1) >= 2:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_VEL_002",
                    ruleName="High-Volume Velocity Drain",
                    category="VELOCITY",
                    severity="HIGH",
                    action="REVIEW",
                    reason=(
                        f"Cumulative volume in past 1 hour reached ${(amount_sum_1h + amount):,.2f} "
                        f"across {txn_count_1h + 1} transactions."
                    ),
                    details={"amountSum1h": amount_sum_1h + amount, "txnCount1h": txn_count_1h + 1},
                )
            )

        # -------------------------------------------------------------------
        # RULE 6: Outlier Amount on Unrecognized Device
        # -------------------------------------------------------------------
        if is_new_device and is_amount_outlier and not cold_start:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_DEV_003",
                    ruleName="Spending Outlier on New Device",
                    category="DEVICE_AMOUNT",
                    severity="HIGH",
                    action="REVIEW",
                    reason=(
                        f"Amount of ${amount:,.2f} exceeds user's normal spending range "
                        f"(IQR upper fence: ${iqr_high:,.2f}) and originates from a new device."
                    ),
                    details={"amount": amount, "iqrHigh": iqr_high, "deviceId": device_id},
                )
            )

        # -------------------------------------------------------------------
        # RULE 7: High Value Transfer to First-Time Destination
        # -------------------------------------------------------------------
        if is_new_dest and amount >= 20000.0 and is_high_risk_type:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_DST_001",
                    ruleName="High-Value First-Time Beneficiary",
                    category="DESTINATION",
                    severity="MEDIUM",
                    action="REVIEW",
                    reason=(
                        f"Large {txn_type} of ${amount:,.2f} sent to a first-time, "
                        f"unverified beneficiary ({name_dest})."
                    ),
                    details={"amount": amount, "nameDest": name_dest, "type": txn_type},
                )
            )

        # -------------------------------------------------------------------
        # RULE 8: Shared Device Multi-Accounting (Fraud Ring)
        # -------------------------------------------------------------------
        if device_user_count >= 3:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_DEV_004",
                    ruleName="Shared Device Multi-Account Activity",
                    category="DEVICE_LOCATION",
                    severity="HIGH",
                    action="REVIEW",
                    reason=(
                        f"Device {device_id} is associated with {device_user_count} distinct "
                        f"user accounts (possible device emulator farm / fraud ring)."
                    ),
                    details={"deviceId": device_id, "deviceUserCount": device_user_count},
                )
            )

        # -------------------------------------------------------------------
        # RULE 9: Cold Start High-Exposure Transaction
        # -------------------------------------------------------------------
        if cold_start and amount >= 50000.0 and is_high_risk_type:
            alerts.append(
                FraudAlert(
                    ruleId="RULE_CLD_001",
                    ruleName="Cold Start High-Exposure Transaction",
                    category="COLD_START",
                    severity="MEDIUM",
                    action="REVIEW",
                    reason=(
                        f"New unestablished account (< 5 txns) attempted high-value "
                        f"{txn_type} of ${amount:,.2f}."
                    ),
                    details={"amount": amount, "type": txn_type},
                )
            )

        # -------------------------------------------------------------------
        # Compute Overall Action and Severity
        # -------------------------------------------------------------------
        if not alerts:
            return AlertEngineResult(
                decision="ALLOW",
                manualAlertScore=0,
                highestSeverity="NONE",
                alertCount=0,
                alerts=[],
            )

        # Determine highest severity
        highest_sev = "LOW"
        raw_score = 0
        has_block_action = False
        has_review_action = False

        for a in alerts:
            raw_score += cls.SEVERITY_WEIGHTS.get(a.severity, 10)
            if a.action == "BLOCK":
                has_block_action = True
            elif a.action == "REVIEW":
                has_review_action = True

            if cls.SEVERITY_HIERARCHY.index(a.severity) > cls.SEVERITY_HIERARCHY.index(highest_sev):
                highest_sev = a.severity

        final_score = min(raw_score, 100)

        if has_block_action:
            decision = "BLOCK"
        elif has_review_action or final_score >= 40:
            decision = "REVIEW"
        else:
            decision = "ALLOW"

        return AlertEngineResult(
            decision=decision,
            manualAlertScore=final_score,
            highestSeverity=highest_sev,
            alertCount=len(alerts),
            alerts=alerts,
        )
