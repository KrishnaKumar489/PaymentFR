"""
checks.py
==========
Pre-authorization rule checks and signal extraction.
Supports both legacy direct check dictionaries and full feature/alert integration.
"""

from typing import Any, Dict, Optional
import redis_profile
from feature_builder import FeatureBuilder
from alerts import AlertEngine, AlertEngineResult

HIGH_RISK_TYPES = {"TRANSFER", "CASH_OUT"}


def run_checks(
    txn: dict, profile: dict, is_known_dest: Optional[bool] = None, velocity_threshold: int = 5
) -> dict:
    """
    Evaluates fast boolean checks on top of the pre-transaction profile.
    Maintains full backward compatibility.
    """
    has_any_history = profile.get("totalTxnCount", 0) > 0

    device_id = txn.get("deviceId")
    channel = txn.get("channel")
    ip_addr = txn.get("ipAddress")
    location_bucket = redis_profile.bucket_location(txn.get("geoLat"), txn.get("geoLon"))

    if is_known_dest is None and has_any_history and txn.get("nameDest"):
        user_id = profile.get("userId", txn.get("nameOrig"))
        is_known_dest = redis_profile.is_known_destination(user_id, txn.get("nameDest"))

    checks = {
        "isKnownDevice": (
            None if not has_any_history or not device_id
            else device_id in profile.get("deviceIds", [])
        ),
        "isKnownChannel": (
            None if not has_any_history or not channel
            else channel in profile.get("channels", [])
        ),
        "isKnownLocation": (
            None if not has_any_history or not location_bucket
            else location_bucket in profile.get("locations", [])
        ),
        "isKnownIp": (
            None if not has_any_history or not ip_addr
            else ip_addr in profile.get("ipAddresses", [])
        ),
        "isKnownDestination": (
            None if not has_any_history else bool(is_known_dest)
        ),
        "isAmountOutlier": profile.get("isAmountOutlier"),
        "isHighVelocity": (profile.get("txnCount1h", 0) + 1) >= velocity_threshold,
        "isHighRiskType": txn.get("type") in HIGH_RISK_TYPES,
        "isImpossibleTravel": bool(profile.get("isImpossibleTravel", False)),
        "fullBalanceDrainRisk": (
            (txn.get("oldbalanceOrg") or 0) > 0
            and (txn.get("amount") or 0) >= (txn.get("oldbalanceOrg") or 0)
        ),
    }
    return checks
