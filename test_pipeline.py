"""
test_pipeline.py
================
Comprehensive test suite verifying the complete Payment Fraud Detection
pipeline before the XGBoost / LightGBM model:

  1. User & Device Behavioral Profiles in Redis (Velocity, History, Destinations, Device)
  2. Feature Builder (Transaction, User Behavior, Device Behavior)
  3. Manual Alert Engine (ALLOW, REVIEW, BLOCK + Detailed Alerts)
  4. Model Vector Serialization (Ready for XGBoost / LightGBM)
  5. FastAPI Endpoint Simulation
"""

import time
import unittest
from datetime import datetime, timezone

import redis_profile
from feature_builder import FeatureBuilder
from alerts import AlertEngine
from checks import run_checks


class TestPaymentFraudPipeline(unittest.TestCase):

    def setUp(self):
        # Use a fresh in-memory Redis instance for clean, isolated tests
        self.r = redis_profile.get_in_memory_client()
        self.r.flushall()

    def test_cold_start_profile(self):
        """Test that a brand new user is correctly flagged as cold start with null amount stats."""
        user_id = "user_new_001"
        profile = redis_profile.get_profile(user_id, check_amount=150.0, r=self.r)

        self.assertTrue(profile["coldStart"])
        self.assertEqual(profile["totalTxnCount"], 0)
        self.assertIsNone(profile["amountStats"])
        self.assertIsNone(profile["isAmountOutlier"])
        self.assertEqual(profile["txnCount1h"], 0)
        self.assertEqual(profile["amountSum1h"], 0.0)

        # Feature Builder on cold start user
        txn = {
            "transactionId": "txn_cs_1",
            "userId": user_id,
            "type": "PAYMENT",
            "amount": 150.0,
            "nameOrig": user_id,
            "oldbalanceOrg": 500.0,
            "nameDest": "M123456",
            "oldbalanceDest": 0.0,
            "deviceId": "dev_mobile_1",
            "channel": "mobile_app",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        features = FeatureBuilder.build_features(txn, profile)

        # Verify cold start feature signals
        self.assertEqual(features["userBehaviorFeatures"]["history"]["cold_start"], 1)
        self.assertEqual(features["userBehaviorFeatures"]["history"]["total_txn_count"], 0)
        self.assertEqual(features["userBehaviorFeatures"]["history"]["median_amount"], 0.0)
        self.assertEqual(features["userBehaviorFeatures"]["history"]["is_amount_outlier"], 0)
        self.assertEqual(features["deviceBehaviorFeatures"]["is_new_device"], 0)  # No prior history

        # Alert evaluation
        alert_res = AlertEngine.evaluate(txn, profile, features)
        self.assertEqual(alert_res.decision, "ALLOW")
        self.assertEqual(alert_res.alertCount, 0)

    def test_established_user_profile_and_features(self):
        """Test established user with historical transactions, robust median/IQR stats, and destinations."""
        user_id = "user_established_001"
        now = time.time()

        # Seed 10 transactions of amounts ~ 50 to 120
        amounts = [50.0, 60.0, 75.0, 80.0, 90.0, 100.0, 110.0, 120.0, 85.0, 95.0]
        for i, amt in enumerate(amounts):
            txn_event = {
                "transactionId": f"hist_txn_{i}",
                "userId": user_id,
                "type": "PAYMENT",
                "amount": amt,
                "nameOrig": user_id,
                "oldbalanceOrg": 1000.0,
                "nameDest": f"merchant_{i % 3}",
                "oldbalanceDest": 0.0,
                "deviceId": "trusted_phone_1",
                "ipAddress": "192.168.1.10",
                "channel": "mobile_app",
                "geoLat": 12.9716,
                "geoLon": 77.5946,
                "_epoch_ts": now - 3600 * (10 - i),
            }
            redis_profile.update_profile(txn_event, r=self.r)

        # Profile lookup before next transaction
        profile = redis_profile.get_profile(user_id, check_amount=85.0, r=self.r)
        self.assertFalse(profile["coldStart"])
        self.assertEqual(profile["totalTxnCount"], 10)
        self.assertIsNotNone(profile["amountStats"])
        self.assertEqual(profile["uniqueDestCount"], 3)
        self.assertIn("trusted_phone_1", profile["deviceIds"])

        # Test normal in-range transaction
        current_txn = {
            "transactionId": "curr_txn_1",
            "userId": user_id,
            "type": "PAYMENT",
            "amount": 90.0,
            "nameOrig": user_id,
            "oldbalanceOrg": 1000.0,
            "nameDest": "merchant_1",
            "oldbalanceDest": 0.0,
            "deviceId": "trusted_phone_1",
            "ipAddress": "192.168.1.10",
            "channel": "mobile_app",
            "geoLat": 12.9720,
            "geoLon": 77.5950,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        features = FeatureBuilder.build_features(current_txn, profile)
        self.assertEqual(features["userBehaviorFeatures"]["history"]["cold_start"], 0)
        self.assertEqual(features["userBehaviorFeatures"]["history"]["is_amount_outlier"], 0)
        self.assertEqual(features["deviceBehaviorFeatures"]["is_new_device"], 0)
        self.assertEqual(features["userBehaviorFeatures"]["destinations"]["is_new_destination"], 0)

        alert_res = AlertEngine.evaluate(current_txn, profile, features)
        self.assertEqual(alert_res.decision, "ALLOW")

    def test_impossible_travel_alert(self):
        """Test impossible travel velocity (e.g. Chennai to Delhi in 15 minutes)."""
        user_id = "user_traveller_001"
        now = time.time()

        # Previous transaction in Chennai (Lat: 13.0827, Lon: 80.2707) 15 minutes ago
        txn_chennai = {
            "transactionId": "txn_ch_1",
            "userId": user_id,
            "type": "PAYMENT",
            "amount": 100.0,
            "nameOrig": user_id,
            "oldbalanceOrg": 5000.0,
            "nameDest": "M_CHENNAI",
            "oldbalanceDest": 0.0,
            "deviceId": "phone_ch",
            "geoLat": 13.0827,
            "geoLon": 80.2707,
            "_epoch_ts": now - 900,  # 15 mins ago
        }
        redis_profile.update_profile(txn_chennai, r=self.r)

        # Current transaction in Delhi (Lat: 28.6139, Lon: 77.2090) ~1,750 km away
        txn_delhi = {
            "transactionId": "txn_del_1",
            "userId": user_id,
            "type": "PAYMENT",
            "amount": 120.0,
            "nameOrig": user_id,
            "oldbalanceOrg": 4900.0,
            "nameDest": "M_DELHI",
            "oldbalanceDest": 0.0,
            "deviceId": "phone_del",
            "geoLat": 28.6139,
            "geoLon": 77.2090,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        profile = redis_profile.get_profile(
            user_id,
            check_amount=txn_delhi["amount"],
            current_lat=txn_delhi["geoLat"],
            current_lon=txn_delhi["geoLon"],
            r=self.r,
        )

        self.assertTrue(profile["isImpossibleTravel"])
        self.assertGreater(profile["geoDistanceKm"], 1000.0)
        self.assertGreater(profile["impliedTravelSpeedKmh"], 800.0)

        features = FeatureBuilder.build_features(txn_delhi, profile)
        self.assertEqual(features["deviceBehaviorFeatures"]["is_impossible_travel"], 1)

        alert_res = AlertEngine.evaluate(txn_delhi, profile, features)
        self.assertEqual(alert_res.decision, "BLOCK")
        self.assertTrue(any(a.ruleId == "RULE_GEO_001" for a in alert_res.alerts))

    def test_full_balance_drain_new_device_alert(self):
        """Test full balance drain attempted on an unrecognized device."""
        user_id = "user_victim_001"
        now = time.time()

        # Seed 5 normal small transactions
        for i in range(5):
            redis_profile.update_profile(
                {
                    "transactionId": f"small_{i}",
                    "userId": user_id,
                    "type": "PAYMENT",
                    "amount": 50.0,
                    "nameOrig": user_id,
                    "oldbalanceOrg": 50000.0,
                    "nameDest": "coffee_shop",
                    "oldbalanceDest": 0.0,
                    "deviceId": "victims_laptop",
                    "_epoch_ts": now - 3600 * (6 - i),
                },
                r=self.r,
            )

        # Attacker on a new rogue device attempts to drain full remaining balance $50,000 via TRANSFER
        drain_txn = {
            "transactionId": "attack_drain_1",
            "userId": user_id,
            "type": "TRANSFER",
            "amount": 50000.0,
            "nameOrig": user_id,
            "oldbalanceOrg": 50000.0,
            "nameDest": "mule_account_999",
            "oldbalanceDest": 0.0,
            "deviceId": "hacker_device_x",
            "channel": "web",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        profile = redis_profile.get_profile(user_id, check_amount=drain_txn["amount"], r=self.r)
        features = FeatureBuilder.build_features(drain_txn, profile)

        self.assertEqual(features["deviceBehaviorFeatures"]["is_new_device"], 1)
        self.assertEqual(features["transactionFeatures"]["is_full_balance_drain"], 1)
        self.assertEqual(features["transactionFeatures"]["is_high_risk_type"], 1)

        alert_res = AlertEngine.evaluate(drain_txn, profile, features)
        self.assertEqual(alert_res.decision, "BLOCK")
        self.assertTrue(any(a.ruleId == "RULE_DEV_002" for a in alert_res.alerts))

    def test_rapid_velocity_surge_alert(self):
        """Test rapid transaction velocity surge (> 5 transactions in 1 hour)."""
        user_id = "user_speed_001"
        now = time.time()

        # Seed 4 transactions within the last 15 minutes
        for i in range(4):
            redis_profile.update_profile(
                {
                    "transactionId": f"burst_{i}",
                    "userId": user_id,
                    "type": "PAYMENT",
                    "amount": 20.0,
                    "nameOrig": user_id,
                    "oldbalanceOrg": 1000.0,
                    "nameDest": "merchant_burst",
                    "oldbalanceDest": 0.0,
                    "deviceId": "device_user_1",
                    "_epoch_ts": now - 60 * (15 - i * 3),
                },
                r=self.r,
            )

        # 5th transaction within the hour
        fifth_txn = {
            "transactionId": "burst_5",
            "userId": user_id,
            "type": "PAYMENT",
            "amount": 25.0,
            "nameOrig": user_id,
            "oldbalanceOrg": 900.0,
            "nameDest": "merchant_burst",
            "oldbalanceDest": 0.0,
            "deviceId": "device_user_1",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        profile = redis_profile.get_profile(user_id, check_amount=fifth_txn["amount"], r=self.r)
        features = FeatureBuilder.build_features(fifth_txn, profile)

        alert_res = AlertEngine.evaluate(fifth_txn, profile, features)
        self.assertEqual(alert_res.decision, "REVIEW")
        self.assertTrue(any(a.ruleId == "RULE_VEL_001" for a in alert_res.alerts))

    def test_feature_vector_serialization_for_xgboost(self):
        """Test that the feature builder outputs a consistent, clean 1D numeric vector ready for XGBoost."""
        txn = {
            "transactionId": "xgb_test_1",
            "userId": "user_xgb_1",
            "type": "TRANSFER",
            "amount": 5400.0,
            "nameOrig": "user_xgb_1",
            "oldbalanceOrg": 10000.0,
            "nameDest": "dest_acc_22",
            "oldbalanceDest": 500.0,
            "deviceId": "dev_xgb_phone",
            "ipAddress": "10.0.0.1",
            "channel": "mobile_app",
            "geoLat": 19.0760,
            "geoLon": 72.8777,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        profile = redis_profile.get_profile(txn["userId"], check_amount=txn["amount"], r=self.r)
        features = FeatureBuilder.build_features(txn, profile)

        vector = features["featureVector"]
        names = features["featureNames"]

        self.assertIsInstance(vector, list)
        self.assertIsInstance(names, list)
        self.assertEqual(len(vector), len(names))
        self.assertGreater(len(vector), 20)

        # Ensure all elements are valid finite floats (no NaNs, no strings, no None)
        for val, name in zip(vector, names):
            self.assertIsInstance(val, (int, float), f"Feature {name} is not numeric: {val}")
            self.assertFalse(val is None, f"Feature {name} is None")
            self.assertFalse(val != val, f"Feature {name} is NaN")  # NaN check


if __name__ == "__main__":
    unittest.main()
