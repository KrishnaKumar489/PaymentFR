"""
main.py
========
FastAPI layer over the payment fraud detection pipeline.

Implements the complete pre-model architecture:
  1. Ingestion of Payment transactions
  2. Rolling User & Device Profile lookup from Redis
  3. Feature Builder across 3 pillars:
     - Transaction Features
     - User Behavior (Velocity, History, Destinations)
     - Device Behavior
  4. Manual Heuristic Alert Engine (ALLOW, REVIEW, BLOCK + FRAUD ALERTS)
  5. 1D Feature Vector serialization ready for XGBoost / LightGBM

Endpoints:
  - POST /evaluate                     Complete pre-model pipeline (Features + Manual Alerts)
  - POST /features                     Extract only the feature vectors
  - POST /alerts/check                 Evaluate only manual heuristic rules
  - POST /score                        Pre-authorization score endpoint (backward compatible)
  - GET  /profile/{user_id}            Rolling behavioral profile
  - GET  /transactions/{name_orig}     Recent raw transactions from SQLite
  - GET  /users/{user_id}/transactions User transactions
  - GET  /stats                        Ingestion stats
  - POST /ingest                       Publish transaction to Kafka or local store
  - GET  /health                       Liveness check

Run:
    uvicorn main:app --reload --port 8000
"""

import json
import os
import socket
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from kafka import KafkaProducer
from pydantic import BaseModel, Field

import db
import identity
import llm_arbiter
from llm_arbiter import LLMArbiter, LLMDecisionResult
import model
import redis_profile
from alerts import AlertEngine, AlertEngineResult, FraudAlert
from checks import run_checks
from feature_builder import FeatureBuilder


_scorer: Optional[model.FraudScorer] = None


def get_scorer() -> Optional[model.FraudScorer]:
    global _scorer
    if _scorer is None:
        _scorer = model.FraudScorer.load()
    return _scorer

app = FastAPI(
    title="Payment Fraud Detection Pipeline",
    description="Feature Engineering, User/Device Behavioral Profiles, Manual Alert Engine, and LightGBM + IsolationForest scoring",
    version="2.1.0",
)

KAFKA_HOST = "127.0.0.1"
KAFKA_PORT = 9092
KAFKA_BOOTSTRAP = f"{KAFKA_HOST}:{KAFKA_PORT}"
TOPIC = "raw-transactions"

_producer: Optional[KafkaProducer] = None
_last_kafka_check = 0.0
_kafka_available = False


def _is_port_open(host: str, port: int, timeout: float = 0.05) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect((host, port))
            return True
    except Exception:
        return False


@app.on_event("startup")
def startup():
    db.init_db()
    if get_scorer() is not None:
        print("Fraud model loaded (LightGBM + IsolationForest)")
    else:
        print("WARNING: fraud model artifacts not found - running rules-only")


def get_producer() -> Optional[KafkaProducer]:
    global _producer, _last_kafka_check, _kafka_available
    now = time.time()

    if _producer is not None and _kafka_available:
        return _producer

    if (now - _last_kafka_check) < 10.0 and not _kafka_available:
        return None

    _last_kafka_check = now
    if not _is_port_open(KAFKA_HOST, KAFKA_PORT):
        _kafka_available = False
        _producer = None
        return None

    try:
        _producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            request_timeout_ms=500,
            max_block_ms=500,
        )
        _kafka_available = True
        return _producer
    except Exception:
        _kafka_available = False
        _producer = None
        return None


def _to_dict(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


class AlertStatusIn(BaseModel):
    status: str = Field(..., pattern="^(open|acknowledged|resolved)$")


class CaseStatusIn(BaseModel):
    status: str = Field(..., pattern="^(open|investigating|closed)$")


class TransactionIn(BaseModel):
    type: str = Field(..., example="TRANSFER")
    amount: float = Field(..., example=181000.0)
    nameOrig: str = Field(..., example="C1231006815")
    oldbalanceOrg: float = Field(0.0, example=181000.0)
    nameDest: str = Field(..., example="C1666544295")
    oldbalanceDest: float = Field(0.0, example=0.0)
    userId: Optional[str] = Field(None, example="user_42")
    deviceId: Optional[str] = Field(None, example="device-88")
    ipAddress: Optional[str] = Field(None, example="192.168.1.50")
    channel: Optional[str] = Field("mobile_app", example="mobile_app")
    geoLat: Optional[float] = Field(None, example=12.9716)
    geoLon: Optional[float] = Field(None, example=77.5946)
    sessionId: Optional[str] = Field(None, example="sess_abc123")
    timestamp: Optional[str] = Field(None, example="2026-08-16T14:30:00Z")


class EvaluationResponse(BaseModel):
    transactionId: str
    userId: str
    decision: str  # ALLOW, STEP_UP_AUTH, BLOCK, REVIEW
    manualAlertScore: int
    highestSeverity: str
    alerts: List[FraudAlert]
    featureSummary: Dict[str, Any]
    featureVector: List[float]
    featureNames: List[str]
    modelInputReady: bool = True
    fraudScore: Optional[float] = None
    anomalyScore: Optional[float] = None
    modelThreshold: Optional[float] = None
    modelAvailable: bool = False
    riskLevel: str = "NONE"
    authMechanism: str = "NONE"
    llmDecision: Optional[LLMDecisionResult] = None
    nextStep: str = "AI Risk Arbitration & Adaptive Authentication Complete"


@app.get("/health")
def health():
    return {"status": "ok", "service": "Payment Fraud Detection Pre-Model Service"}


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/profile/{user_id}")
def get_profile(
    user_id: str,
    amount: Optional[float] = Query(None, description="Check if this amount is an outlier"),
    lat: Optional[float] = Query(None, description="Current latitude for travel speed check"),
    lon: Optional[float] = Query(None, description="Current longitude for travel speed check"),
):
    """
    Returns the user's complete rolling behavioral profile from Redis:
    - Sliding window amount statistics (Median, IQR, Trimmed Mean)
    - Velocity counts (1h, 24h, 7d) and amount sums (1h, 24h, 7d)
    - Device, IP, Channel, and Coarse Location sets
    - Cold-start flag
    - Geo-distance & travel speed calculation if coordinates provided
    """
    return redis_profile.get_profile(
        user_id,
        check_amount=amount,
        current_lat=lat,
        current_lon=lon,
    )


@app.post("/evaluate", response_model=EvaluationResponse)
def evaluate_payment(txn: TransactionIn):
    """
    Main Pre-Model Pipeline Endpoint:
    ---------------------------------
    1. Ingests Payment transaction payload.
    2. Resolves User Identity.
    3. Fetches User/Device profile state from Redis BEFORE this transaction.
    4. Executes Feature Builder across:
       - Transaction Features (amount, log amount, drain ratios, types, times)
       - User Behavior (Velocity 1h/24h/7d counts & sums, History stats, Destination novelty)
       - Device Behavior (novelty, geo-distance, impossible travel speed, shared device count)
    5. Runs Heuristic Manual Alert Engine (evaluating ALLOW, REVIEW, BLOCK actions + FRAUD ALERTS).
    6. Produces model-ready 1D numeric feature vector with standardized feature names.
    """
    txn_dict = _to_dict(txn)
    user_id = identity.resolve_user_id(txn_dict)
    txn_dict["userId"] = user_id
    txn_id = txn_dict.get("transactionId") or str(uuid.uuid4())
    txn_dict["transactionId"] = txn_id

    # 1. Fetch pre-transaction profile state from Redis
    profile = redis_profile.get_profile(
        user_id=user_id,
        check_amount=txn.amount,
        current_lat=txn.geoLat,
        current_lon=txn.geoLon,
    )

    # 2. Build model features across all 3 pillars
    features = FeatureBuilder.build_features(txn_dict, profile)

    # 3. Evaluate heuristic manual fraud rules
    alert_result = AlertEngine.evaluate(txn_dict, profile, features)

    # 4. ML fraud + anomaly scoring (LightGBM + Isolation Forest)
    scorer = get_scorer()
    model_result = (
        scorer.predict_vector(features["featureVector"], features["featureNames"])
        if scorer is not None
        else {
            "modelAvailable": False, "fraudScore": None, "anomalyScore": None,
            "modelThreshold": None,
        }
    )

    # 5. LLM Risk Arbitration & Adaptive Authentication (Google Gemini)
    llm_result = LLMArbiter.evaluate(txn_dict, profile, features, alert_result, model_result)
    fused_decision = llm_result.finalDecision if llm_result.triggered else alert_result.decision

    # 6. Persist evaluation + alerts -> real-time monitor feed, triage queue,
    #    and investigation records.
    now_epoch = time.time()
    db.insert_evaluation({
        "transaction_id": txn_id,
        "user_id": user_id,
        "name_orig": txn.nameOrig,
        "txn_type": txn.type,
        "amount": txn.amount,
        "name_dest": txn.nameDest,
        "device_id": txn.deviceId,
        "decision": fused_decision,
        "manual_alert_score": alert_result.manualAlertScore,
        "highest_severity": alert_result.highestSeverity,
        "fraud_score": model_result.get("fraudScore"),
        "anomaly_score": model_result.get("anomalyScore"),
        "model_threshold": model_result.get("modelThreshold"),
        "model_available": 1 if model_result.get("modelAvailable") else 0,
        "alert_count": len(alert_result.alerts),
        "llm_triggered": 1 if llm_result.triggered else 0,
        "risk_level": llm_result.riskLevel,
        "final_decision": fused_decision,
        "auth_mechanism": llm_result.authMechanism,
        "llm_reasoning": llm_result.reasoning,
        "user_facing_message": llm_result.userFacingMessage,
        "investigator_notes": llm_result.investigatorNotes,
        "llm_latency_ms": llm_result.latencyMs,
        "created_at": now_epoch,
    })
    for a in alert_result.alerts:
        db.insert_alert({
            "transaction_id": txn_id,
            "user_id": user_id,
            "rule_id": a.ruleId,
            "rule_name": a.ruleName,
            "category": a.category,
            "severity": a.severity,
            "action": a.action,
            "reason": a.reason,
            "details": json.dumps(a.details) if a.details else None,
            "created_at": now_epoch,
        })

    return EvaluationResponse(
        transactionId=txn_id,
        userId=user_id,
        decision=fused_decision,
        manualAlertScore=alert_result.manualAlertScore,
        highestSeverity=alert_result.highestSeverity,
        alerts=alert_result.alerts,
        featureSummary={
            "transaction": features["transactionFeatures"],
            "userBehavior": features["userBehaviorFeatures"],
            "deviceBehavior": features["deviceBehaviorFeatures"],
        },
        featureVector=features["featureVector"],
        featureNames=features["featureNames"],
        modelInputReady=True,
        fraudScore=model_result.get("fraudScore"),
        anomalyScore=model_result.get("anomalyScore"),
        modelThreshold=model_result.get("modelThreshold"),
        modelAvailable=model_result.get("modelAvailable", False),
        riskLevel=llm_result.riskLevel,
        authMechanism=llm_result.authMechanism or "NONE",
        llmDecision=llm_result,
        nextStep="AI Risk Arbitration & Adaptive Authentication Complete",
    )


@app.post("/features")
def extract_features(txn: TransactionIn):
    """Returns only the engineered feature blocks and flat numeric vector."""
    txn_dict = _to_dict(txn)
    user_id = identity.resolve_user_id(txn_dict)
    txn_dict["userId"] = user_id

    profile = redis_profile.get_profile(
        user_id=user_id,
        check_amount=txn.amount,
        current_lat=txn.geoLat,
        current_lon=txn.geoLon,
    )

    features = FeatureBuilder.build_features(txn_dict, profile)
    return {
        "userId": user_id,
        "features": features,
    }


@app.post("/alerts/check")
def check_alerts(txn: TransactionIn):
    """Evaluates manual heuristic fraud rules and returns triggered alerts."""
    txn_dict = _to_dict(txn)
    user_id = identity.resolve_user_id(txn_dict)
    txn_dict["userId"] = user_id

    profile = redis_profile.get_profile(
        user_id=user_id,
        check_amount=txn.amount,
        current_lat=txn.geoLat,
        current_lon=txn.geoLon,
    )

    features = FeatureBuilder.build_features(txn_dict, profile)
    alert_result = AlertEngine.evaluate(txn_dict, profile, features)
    return _to_dict(alert_result)


@app.post("/score")
def score(txn: TransactionIn):
    """
    Pre-authorization check endpoint (enhanced with full features, alerts,
    and LLM Risk Arbitration).
    """
    txn_dict = _to_dict(txn)
    user_id = identity.resolve_user_id(txn_dict)
    txn_dict["userId"] = user_id

    profile = redis_profile.get_profile(
        user_id=user_id,
        check_amount=txn.amount,
        current_lat=txn.geoLat,
        current_lon=txn.geoLon,
    )

    is_known_dest = None
    if profile.get("totalTxnCount", 0) > 0:
        is_known_dest = redis_profile.is_known_destination(user_id, txn.nameDest)

    checks = run_checks(txn_dict, profile, is_known_dest, velocity_threshold=5)
    features = FeatureBuilder.build_features(txn_dict, profile)
    alert_result = AlertEngine.evaluate(txn_dict, profile, features)

    scorer = get_scorer()
    model_result = (
        scorer.predict_vector(features["featureVector"], features["featureNames"])
        if scorer is not None
        else {"modelAvailable": False, "fraudScore": None, "anomalyScore": None}
    )

    llm_result = LLMArbiter.evaluate(txn_dict, profile, features, alert_result, model_result)
    fused_decision = llm_result.finalDecision if llm_result.triggered else alert_result.decision

    return {
        "userId": user_id,
        "checks": checks,
        "decision": fused_decision,
        "manualAlertScore": alert_result.manualAlertScore,
        "alerts": alert_result.alerts,
        "profile": profile,
        "featureVector": features["featureVector"],
        "featureNames": features["featureNames"],
        "modelAvailable": model_result.get("modelAvailable", False),
        "fraudScore": model_result.get("fraudScore"),
        "anomalyScore": model_result.get("anomalyScore"),
        "modelThreshold": model_result.get("modelThreshold"),
        "llmDecision": _to_dict(llm_result),
    }


@app.get("/monitor/recent")
def monitor_recent(limit: int = Query(50, ge=1, le=500)):
    """Most recent scored transactions — the real-time monitoring feed."""
    return {"items": db.recent_evaluations(limit=limit)}


@app.get("/monitor/summary")
def monitor_summary():
    """KPI rollup for the monitoring dashboard (live totals + averages)."""
    return db.monitor_summary()


@app.get("/alerts")
def list_alerts(
    status: Optional[str] = Query(None, pattern="^(open|acknowledged|resolved)$"),
    severity: Optional[str] = Query(None, pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Alert triage queue with status / severity filters."""
    return db.list_alerts(status=status, severity=severity, limit=limit, offset=offset)


@app.post("/alerts/{alert_id}/status")
def set_alert_status(alert_id: int, body: AlertStatusIn):
    """Acknowledge or resolve an alert (triage workflow)."""
    if not db.update_alert_status(alert_id, body.status):
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"id": alert_id, "status": body.status}


@app.get("/evaluations/{transaction_id}")
def evaluation_detail(transaction_id: str):
    """Investigation record: the evaluation plus its full alert set."""
    ev = db.get_evaluation(transaction_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return {"evaluation": ev, "alerts": db.get_alerts_for_transaction(transaction_id)}


@app.post("/evaluations/{transaction_id}/status")
def set_case_status(transaction_id: str, body: CaseStatusIn):
    """Move an investigation case through open -> investigating -> closed."""
    if not db.set_case_status(transaction_id, body.status):
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return {"transaction_id": transaction_id, "status": body.status}


@app.get("/transactions/{name_orig}")
def get_transactions(name_orig: str, limit: int = 50):
    rows = db.get_transactions_for_account(name_orig, limit=limit)
    if not rows:
        raise HTTPException(status_code=404, detail="No transactions found for this account")
    return {"nameOrig": name_orig, "count": len(rows), "transactions": rows}


@app.get("/users/{user_id}/transactions")
def get_user_transactions(user_id: str, limit: int = 50):
    rows = db.get_transactions_for_user(user_id, limit=limit)
    if not rows:
        raise HTTPException(status_code=404, detail="No transactions found for this user")
    return {"userId": user_id, "count": len(rows), "transactions": rows}


@app.get("/stats")
def stats():
    return db.get_stats()


@app.post("/ingest")
def ingest(txn: TransactionIn):
    """Publishes transaction to Kafka or inserts directly into local DB + Redis."""
    event = {
        "transactionId": str(uuid.uuid4()),
        "step": int(datetime.now(timezone.utc).timestamp() // 3600),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **_to_dict(txn),
    }
    user_id = identity.resolve_user_id(event)
    event["userId"] = user_id
    event["_epoch_ts"] = datetime.now(timezone.utc).timestamp()

    producer = get_producer()
    if producer:
        producer.send(TOPIC, key=event["nameOrig"], value=event)
        producer.flush()
        status_msg = "published_to_kafka"
    else:
        db.insert_transaction(event)
        redis_profile.update_profile(event)
        status_msg = "ingested_locally"

    return {
        "status": status_msg,
        "transactionId": event["transactionId"],
        "userId": user_id,
    }
