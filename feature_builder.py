"""
feature_builder.py
==================
Builds structured, model-ready feature vectors for payment fraud detection
matching the 3 architectural pillars:

                ┌──────────────────┐
                │ Feature Builder  │
                └────────┬─────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
     Transaction     User Behavior   Device Behavior
          │              │              │
          │        ┌─────┴─────┐        │
          │        │ Velocity   │        │
          │        │ History    │        │
          │        │ Destinations│       │
          │        └───────────┘        │
          │              │              │
          └──────────────┼──────────────┘
                         ▼
                  XGBoost / LightGBM

Feature Blocks:
1. Transaction Features:
   - Raw amount, log amount, initial sender/receiver balances, balance drain ratios,
     transaction type one-hot encoding, high-risk type flags, temporal features (hour, night, weekend).
2. User Behavior Features:
   - Velocity: 1h / 24h / 7d txn counts and amount sums, velocity surge ratios, time delta.
   - History: Account age, total transactions, windowed median/IQR/trimmed-mean stats,
     IQR normalized deviation score, outlier flag, cold start indicator.
   - Destinations: Unique recipient count, new beneficiary novelty, high-value new beneficiary flag.
3. Device & Network Behavior Features:
   - Device novelty (isNewDevice), IP novelty, channel novelty, coarse location novelty.
   - Haversine physical distance (km) and implied travel velocity (km/h).
   - Impossible travel indicator (>800 km/h jump).
   - Device reputation & sharing (device_user_count, is_shared_device).
"""

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import redis_profile

HIGH_RISK_TYPES = {"TRANSFER", "CASH_OUT"}
ALL_TXN_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


def _parse_timestamp(ts_val: Any) -> datetime:
    if isinstance(ts_val, datetime):
        return ts_val if ts_val.tzinfo else ts_val.replace(tzinfo=timezone.utc)
    if isinstance(ts_val, (int, float)):
        return datetime.fromtimestamp(ts_val, tz=timezone.utc)
    if isinstance(ts_val, str):
        try:
            return datetime.fromisoformat(ts_val.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.now(timezone.utc)


class FeatureBuilder:
    """Feature engineering engine for real-time payment fraud detection."""

    @staticmethod
    def build_transaction_features(txn: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts intrinsic transaction level signals."""
        amount = float(txn.get("amount", 0.0))
        old_balance_org = float(txn.get("oldbalanceOrg", 0.0) or 0.0)
        old_balance_dest = float(txn.get("oldbalanceDest", 0.0) or 0.0)
        txn_type = str(txn.get("type", "PAYMENT")).upper()

        # Log transform for skewed amounts
        log_amount = round(math.log1p(max(amount, 0.0)), 4)

        # Balance drain ratios
        balance_drain_ratio = round(
            min(amount / (old_balance_org + 1.0), 100.0) if old_balance_org > 0 else 1.0, 4
        )
        is_full_balance_drain = int(old_balance_org > 0 and amount >= old_balance_org)
        orig_had_zero_balance = int(old_balance_org == 0)
        dest_had_zero_balance = int(old_balance_dest == 0)

        # One-hot encoding of transaction types
        type_one_hot = {
            f"type_{t}": int(txn_type == t) for t in ALL_TXN_TYPES
        }
        is_high_risk_type = int(txn_type in HIGH_RISK_TYPES)

        # Temporal features
        dt = _parse_timestamp(txn.get("timestamp") or txn.get("_epoch_ts"))
        hour_of_day = dt.hour
        is_night_txn = int(0 <= hour_of_day <= 5)
        day_of_week = dt.weekday()
        is_weekend = int(day_of_week in (5, 6))

        return {
            "amount": round(amount, 2),
            "log_amount": log_amount,
            "old_balance_org": round(old_balance_org, 2),
            "old_balance_dest": round(old_balance_dest, 2),
            "balance_drain_ratio": balance_drain_ratio,
            "is_full_balance_drain": is_full_balance_drain,
            "orig_had_zero_balance": orig_had_zero_balance,
            "dest_had_zero_balance": dest_had_zero_balance,
            **type_one_hot,
            "is_high_risk_type": is_high_risk_type,
            "hour_of_day": hour_of_day,
            "is_night_txn": is_night_txn,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
        }

    @staticmethod
    def build_user_behavior_features(
        txn: Dict[str, Any], profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extracts user behavioral signals across Velocity, History, and Destinations."""
        amount = float(txn.get("amount", 0.0))
        name_dest = txn.get("nameDest")
        is_cold_start = bool(profile.get("coldStart", True))

        # --- 1. VELOCITY ---
        txn_count_1h = int(profile.get("txnCount1h", 0))
        txn_count_24h = int(profile.get("txnCount24h", 0))
        txn_count_7d = int(profile.get("txnCount7d", 0))

        amount_sum_1h = float(profile.get("amountSum1h", 0.0))
        amount_sum_24h = float(profile.get("amountSum24h", 0.0))
        amount_sum_7d = float(profile.get("amountSum7d", 0.0))

        # Surge ratios: ratio of recent 1h rate vs hourly average over 24h
        hourly_avg_count_24h = max(txn_count_24h / 24.0, 0.05)
        velocity_1h_to_24h_ratio = round(min(txn_count_1h / hourly_avg_count_24h, 20.0), 2)

        hourly_avg_amount_24h = max(amount_sum_24h / 24.0, 1.0)
        amount_velocity_1h_to_24h_ratio = round(
            min(amount_sum_1h / hourly_avg_amount_24h, 20.0), 2
        )

        time_since_last_txn_sec = float(profile.get("timeSinceLastTxnSec", 86400.0))

        velocity_features = {
            "txn_count_1h": txn_count_1h,
            "txn_count_24h": txn_count_24h,
            "txn_count_7d": txn_count_7d,
            "amount_sum_1h": round(amount_sum_1h, 2),
            "amount_sum_24h": round(amount_sum_24h, 2),
            "amount_sum_7d": round(amount_sum_7d, 2),
            "velocity_1h_to_24h_ratio": velocity_1h_to_24h_ratio,
            "amount_velocity_1h_to_24h_ratio": amount_velocity_1h_to_24h_ratio,
            "time_since_last_txn_sec": round(time_since_last_txn_sec, 1),
        }

        # --- 2. HISTORY ---
        total_txn_count = int(profile.get("totalTxnCount", 0))
        account_age_days = float(profile.get("accountAgeDays", 0.0))

        amount_stats = profile.get("amountStats")
        if not is_cold_start and amount_stats:
            median_amount = float(amount_stats.get("medianAmount", 0.0))
            iqr_amount = float(amount_stats.get("iqr", 0.0))
            trimmed_mean_amount = float(amount_stats.get("trimmedMeanAmount", 0.0))
            amount_to_median_ratio = round(
                min(amount / (median_amount + 1.0), 50.0), 2
            )
            amount_deviation_score = round(
                (amount - trimmed_mean_amount) / (iqr_amount + 1.0), 2
            )
            is_amount_outlier = int(bool(profile.get("isAmountOutlier", False)))
        else:
            # Cold start defaults
            median_amount = 0.0
            iqr_amount = 0.0
            trimmed_mean_amount = 0.0
            amount_to_median_ratio = 1.0
            amount_deviation_score = 0.0
            is_amount_outlier = 0

        # Type proportions in user history
        type_counts = profile.get("typeCounts", {})
        hist_transfers = type_counts.get("TRANSFER", 0)
        hist_cashouts = type_counts.get("CASH_OUT", 0)
        hist_transfer_ratio = (
            round(hist_transfers / total_txn_count, 2) if total_txn_count > 0 else 0.0
        )
        hist_cash_out_ratio = (
            round(hist_cashouts / total_txn_count, 2) if total_txn_count > 0 else 0.0
        )

        history_features = {
            "cold_start": int(is_cold_start),
            "account_age_days": round(account_age_days, 1),
            "total_txn_count": total_txn_count,
            "median_amount": round(median_amount, 2),
            "iqr_amount": round(iqr_amount, 2),
            "trimmed_mean_amount": round(trimmed_mean_amount, 2),
            "amount_to_median_ratio": amount_to_median_ratio,
            "amount_deviation_score": amount_deviation_score,
            "is_amount_outlier": is_amount_outlier,
            "hist_transfer_ratio": hist_transfer_ratio,
            "hist_cash_out_ratio": hist_cash_out_ratio,
        }

        # --- 3. DESTINATIONS ---
        unique_dest_count = int(profile.get("uniqueDestCount", 0))
        # Check destination novelty
        is_known_dest = redis_profile.is_known_destination(profile["userId"], name_dest)
        is_new_destination = int(not is_known_dest) if (total_txn_count > 0 and name_dest) else int(total_txn_count == 0)

        is_new_dest_high_amount = int(
            is_new_destination == 1 and (is_amount_outlier == 1 or amount >= 10000.0)
        )

        destination_features = {
            "unique_dest_count": unique_dest_count,
            "is_new_destination": is_new_destination,
            "is_new_dest_high_amount": is_new_dest_high_amount,
        }

        return {
            "velocity": velocity_features,
            "history": history_features,
            "destinations": destination_features,
        }

    @staticmethod
    def build_device_behavior_features(
        txn: Dict[str, Any], profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extracts device, network, IP, channel, and geolocation novelty signals."""
        total_txn_count = int(profile.get("totalTxnCount", 0))
        has_history = total_txn_count > 0

        device_id = txn.get("deviceId")
        ip_addr = txn.get("ipAddress")
        channel = txn.get("channel")
        lat = txn.get("geoLat")
        lon = txn.get("geoLon")
        loc_bucket = redis_profile.bucket_location(lat, lon)

        known_devices = profile.get("deviceIds", [])
        known_ips = profile.get("ipAddresses", [])
        known_channels = profile.get("channels", [])
        known_locations = profile.get("locations", [])

        # Novelty flags: 1 if novel/unseen, 0 if recognized
        is_new_device = int(device_id not in known_devices) if (has_history and device_id) else 0
        is_new_ip = int(ip_addr not in known_ips) if (has_history and ip_addr) else 0
        is_new_channel = int(channel not in known_channels) if (has_history and channel) else 0
        is_new_location = int(loc_bucket not in known_locations) if (has_history and loc_bucket) else 0

        # Physical location distance & travel speed
        geo_distance_km = float(profile.get("geoDistanceKm", 0.0))
        implied_speed_kmh = float(profile.get("impliedTravelSpeedKmh", 0.0))
        is_impossible_travel = int(bool(profile.get("isImpossibleTravel", False)))

        # Multi-user device sharing (fraud ring detection)
        device_user_count = redis_profile.get_device_user_count(device_id)
        is_shared_device = int(device_user_count >= 2)

        return {
            "known_devices_count": len(known_devices),
            "is_new_device": is_new_device,
            "is_new_ip": is_new_ip,
            "is_new_channel": is_new_channel,
            "is_new_location": is_new_location,
            "geo_distance_km": round(geo_distance_km, 2),
            "implied_speed_kmh": round(implied_speed_kmh, 2),
            "is_impossible_travel": is_impossible_travel,
            "device_user_count": device_user_count,
            "is_shared_device": is_shared_device,
        }

    @classmethod
    def build_features(
        cls, txn: Dict[str, Any], profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Assembles all feature groups and produces a structured dictionary
        plus a flat 1D numeric vector ready for XGBoost / LightGBM."""
        txn_features = cls.build_transaction_features(txn)
        user_behavior = cls.build_user_behavior_features(txn, profile)
        device_behavior = cls.build_device_behavior_features(txn, profile)

        # Flatten feature groups into a consistent 1D vector
        flattened_dict: Dict[str, float] = {}

        # 1. Transaction
        for k, v in txn_features.items():
            flattened_dict[f"txn__{k}"] = float(v)

        # 2. User Behavior (Velocity, History, Destinations)
        for k, v in user_behavior["velocity"].items():
            flattened_dict[f"vel__{k}"] = float(v)
        for k, v in user_behavior["history"].items():
            flattened_dict[f"hist__{k}"] = float(v)
        for k, v in user_behavior["destinations"].items():
            flattened_dict[f"dest__{k}"] = float(v)

        # 3. Device Behavior
        for k, v in device_behavior.items():
            flattened_dict[f"dev__{k}"] = float(v)

        # Sorted keys for reproducible vector order
        feature_names = sorted(flattened_dict.keys())
        feature_vector = [flattened_dict[k] for k in feature_names]

        return {
            "transactionFeatures": txn_features,
            "userBehaviorFeatures": user_behavior,
            "deviceBehaviorFeatures": device_behavior,
            "featureVector": feature_vector,
            "featureNames": feature_names,
            "featureMap": flattened_dict,
        }
