"""
producer.py
============
Publishes transactions to the Kafka topic `raw-transactions`.

Two modes:
  --source paysim    Replays rows from a PaySim CSV, ordered by `step`,
                      with a small delay between batches — this is what
                      makes the demo feel "live" instead of a batch dump.
  --source random     Generates random synthetic transactions continuously,
                      useful if you don't want to wait on file I/O during
                      a live demo.

Usage:
    python producer.py --source paysim --data PS_20174392719_1491204439457_log.csv --speed 200
    python producer.py --source random
"""

import argparse
import json
import random
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from kafka import KafkaProducer

KAFKA_BOOTSTRAP = "localhost:9092"
TOPIC = "raw-transactions"

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def make_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
    )


def to_event(row: dict) -> dict:
    """Convert a PaySim row into the raw-transactions event schema. Note
    newbalance* / isFraud / isFlaggedFraud are intentionally NOT forwarded —
    a real producer wouldn't have them at authorization time either."""
    return {
        "transactionId": str(uuid.uuid4()),
        "step": int(row["step"]),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": row["type"],
        "amount": float(row["amount"]),
        "nameOrig": row["nameOrig"],
        "oldbalanceOrg": float(row["oldbalanceOrg"]),
        "nameDest": row["nameDest"],
        "oldbalanceDest": float(row["oldbalanceDest"]),
        "deviceId": None,
        "ipAddress": None,
        "channel": "mobile_app",
        "geoLat": None,
        "geoLon": None,
        "sessionId": None,
    }


def random_event() -> dict:
    account_pool = [f"C{i}" for i in range(1, 200)]
    # A handful of recurring "home" locations per demo run, so the same
    # account visiting the same coarse area repeatedly is visible in the
    # locations set (rather than every event getting a brand-new spot).
    location_pool = [
        (13.0827, 80.2707),   # Chennai
        (12.9716, 77.5946),   # Bengaluru
        (19.0760, 72.8777),   # Mumbai
        (28.6139, 77.2090),   # Delhi
    ]
    lat, lon = random.choice(location_pool)
    return {
        "transactionId": str(uuid.uuid4()),
        "step": int(time.time() // 3600),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": random.choice(TYPES),
        "amount": round(random.uniform(10, 50000), 2),
        "nameOrig": random.choice(account_pool),
        "oldbalanceOrg": round(random.uniform(0, 100000), 2),
        "nameDest": random.choice(account_pool),
        "oldbalanceDest": round(random.uniform(0, 100000), 2),
        "deviceId": f"device-{random.randint(1, 50)}",
        "ipAddress": f"10.0.{random.randint(0,255)}.{random.randint(0,255)}",
        "channel": random.choice(["mobile_app", "web", "atm"]),
        "geoLat": lat + random.uniform(-0.02, 0.02),
        "geoLon": lon + random.uniform(-0.02, 0.02),
        "sessionId": str(uuid.uuid4()),
    }


def run_paysim(data_path: str, speed: float):
    print(f"Loading {data_path} ...")
    df = pd.read_csv(data_path)
    df = df.sort_values("step").reset_index(drop=True)
    producer = make_producer()

    print(f"Streaming {len(df):,} transactions to topic '{TOPIC}' "
          f"(delay={1/speed:.4f}s per message)...")
    for _, row in df.iterrows():
        event = to_event(row.to_dict())
        producer.send(TOPIC, key=event["nameOrig"], value=event)
        time.sleep(1 / speed)
    producer.flush()
    print("Done.")


def run_random():
    producer = make_producer()
    print(f"Streaming random transactions to topic '{TOPIC}' (Ctrl+C to stop)...")
    try:
        while True:
            event = random_event()
            producer.send(TOPIC, key=event["nameOrig"], value=event)
            print(f"  sent {event['transactionId'][:8]}  {event['type']:<10} "
                  f"{event['amount']:>10.2f}  {event['nameOrig']}")
            time.sleep(random.uniform(0.2, 1.0))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        producer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["paysim", "random"], default="random")
    parser.add_argument("--data", help="Path to PaySim CSV (required for --source paysim)")
    parser.add_argument("--speed", type=float, default=100,
                         help="Messages per second for paysim replay (default: 100)")
    args = parser.parse_args()

    if args.source == "paysim":
        if not args.data:
            raise SystemExit("--data is required when --source paysim")
        run_paysim(args.data, args.speed)
    else:
        run_random()
