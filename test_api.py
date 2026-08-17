"""
test_api.py
===========
FastAPI endpoint testing for /evaluate, /features, /alerts/check, /score, and /profile.
"""

import unittest
from fastapi.testclient import TestClient
import db
from main import app
import redis_profile


class TestFastAPIEndpoints(unittest.TestCase):

    def setUp(self):
        db.init_db()
        self.client = TestClient(app)
        self.r = redis_profile.get_in_memory_client()
        self.r.flushall()

    def test_health(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

    def test_evaluate_endpoint_cold_start(self):
        payload = {
            "type": "PAYMENT",
            "amount": 250.0,
            "nameOrig": "C_TEST_001",
            "oldbalanceOrg": 1000.0,
            "nameDest": "M_TEST_STORE",
            "oldbalanceDest": 0.0,
            "deviceId": "dev_test_phone",
            "channel": "mobile_app",
            "geoLat": 12.9716,
            "geoLon": 77.5946,
        }
        res = self.client.post("/evaluate", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()

        self.assertIn("decision", data)
        self.assertIn("alerts", data)
        self.assertIn("featureSummary", data)
        self.assertIn("featureVector", data)
        self.assertIn("featureNames", data)
        self.assertEqual(data["decision"], "ALLOW")
        self.assertEqual(data["modelInputReady"], True)

    def test_evaluate_endpoint_full_balance_drain(self):
        # First seed a previous transaction on trusted device
        self.client.post(
            "/ingest",
            json={
                "type": "PAYMENT",
                "amount": 50.0,
                "nameOrig": "C_VICTIM_001",
                "oldbalanceOrg": 10000.0,
                "nameDest": "M_TRUSTED",
                "oldbalanceDest": 0.0,
                "deviceId": "trusted_laptop",
            },
        )

        # Attacker drains full balance on new device
        res = self.client.post(
            "/evaluate",
            json={
                "type": "TRANSFER",
                "amount": 10000.0,
                "nameOrig": "C_VICTIM_001",
                "oldbalanceOrg": 10000.0,
                "nameDest": "C_MULE_001",
                "oldbalanceDest": 0.0,
                "deviceId": "hacker_device_rogue",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["decision"], "BLOCK")
        self.assertTrue(any(a["ruleId"] == "RULE_DEV_002" for a in data["alerts"]))

    def test_features_endpoint(self):
        res = self.client.post(
            "/features",
            json={
                "type": "CASH_OUT",
                "amount": 1500.0,
                "nameOrig": "C_USER_FEAT",
                "oldbalanceOrg": 3000.0,
                "nameDest": "M_ATM_1",
                "oldbalanceDest": 0.0,
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("features", data)
        self.assertIn("transactionFeatures", data["features"])
        self.assertIn("userBehaviorFeatures", data["features"])
        self.assertIn("deviceBehaviorFeatures", data["features"])
        self.assertIn("featureVector", data["features"])

    def test_llm_arbiter_trigger_and_fallback(self):
        # Transaction with high risk triggering rule and LLM arbiter
        res = self.client.post(
            "/evaluate",
            json={
                "type": "TRANSFER",
                "amount": 50000.0,
                "nameOrig": "C_LLM_TEST",
                "oldbalanceOrg": 0.0,
                "nameDest": "C_UNKNOWN_DEST",
                "oldbalanceDest": 0.0,
                "deviceId": "dev_test_unknown",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("llmDecision", data)
        self.assertIn("riskLevel", data)
        self.assertIn("authMechanism", data)
        self.assertEqual(data["decision"], "BLOCK")
        self.assertEqual(data["authMechanism"], "HARD_BLOCK")
        self.assertIn(data["riskLevel"], ["HIGH", "CRITICAL"])
        self.assertTrue(data["llmDecision"]["triggered"])


if __name__ == "__main__":
    unittest.main()
