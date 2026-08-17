"""
consumer.py
============
Consumes from Kafka topic `raw-transactions` and, for each transaction:
  1. Writes the raw record to SQLite (durable transaction history).
  2. Updates the account's rolling profile in Redis (velocity + running
     amount stats), so it's ready for the next lookup at scoring time.

This is the "stream processor" box from the architecture — a lightweight
Python stand-in for what you'd run on Flink/ksqlDB at real scale.

Usage:
    python consumer.py
"""

import json
from datetime import datetime, timezone

from kafka import KafkaConsumer

import db
import redis_profile

KAFKA_BOOTSTRAP = "localhost:9092"
TOPIC = "raw-transactions"
GROUP_ID = "fraud-ingestion-consumer"


import identity


def parse_epoch(txn: dict) -> float:
    try:
        return datetime.fromisoformat(txn["timestamp"]).timestamp()
    except (KeyError, ValueError):
        return datetime.now(timezone.utc).timestamp()


def main():
    db.init_db()
    r = redis_profile._client()

    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        group_id=GROUP_ID,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda k: k.decode("utf-8") if k else None,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
    )

    print(f"Consuming from '{TOPIC}' ... (Ctrl+C to stop)")
    processed = 0
    try:
        for message in consumer:
            txn = message.value
            txn["_epoch_ts"] = parse_epoch(txn)
            txn["userId"] = identity.resolve_user_id(txn)

            db.insert_transaction(txn)
            redis_profile.update_profile(txn, r=r)

            processed += 1
            if processed % 100 == 0:
                print(f"  processed {processed:,} transactions "
                      f"(latest: {txn['nameOrig']}, {txn['type']}, {txn['amount']:.2f})")
    except KeyboardInterrupt:
        print(f"\nStopped after {processed:,} transactions.")


if __name__ == "__main__":
    main()
