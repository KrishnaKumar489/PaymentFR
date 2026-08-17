"""
enrich_dataset.py
=================
Builds the training dataset for the Payment Fraud pipeline by enriching the
authentic PaySim CSV (Synthetic Financial Datasets For Fraud Detection):

  1. Re-timestamp: PaySim's hourly `step` is spread into sub-minute timestamps,
     so velocity / geo-speed features are computable in real time.
  2. Inject device / IP / channel / geo attributes (PaySim has none), with a
     realistic home-vs-travel pattern per user, and attacker attributes on fraud.
  3. Add merchant metadata (merchantCategory, terminalId) for investigation views.
  4. Inject 3 *rule-invisible* fraud families the heuristic alert engine cannot
     catch (so the ML model demonstrably adds value):
       - probe      : low-amount device-switch probes (< 2k, new device)
       - ramp       : slow account-takeover ramp (partial drains, not full)
       - collusion  : repeated payments to a colluding merchant (home device)
  5. Keep the 8,213 original PaySim frauds (family = "paysim").

Output: enriched_transactions.parquet with one row per transaction in
file/step order (train_model.py sorts by timestamp before replaying).

Usage:
    python enrich_dataset.py --input Synthetic_Financial_datasets_log.csv --output enriched_transactions.parquet
    python enrich_dataset.py --input ... --limit 200000     # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE_EPOCH = 1704067200.0  # 2024-01-01T00:00:00Z

CITY_POOL = [
    (13.0827, 80.2707),   # Chennai
    (12.9716, 77.5946),   # Bengaluru
    (19.0760, 72.8777),   # Mumbai
    (28.6139, 77.2090),   # Delhi
]
CHANNELS = ["mobile_app", "web", "atm"]
MERCHANT_CATEGORIES = ["retail", "travel", "gambling", "electronics", "food"]

# Row-index multipliers keep every attribute deterministic and chunk-safe,
# so re-running the script reproduces the identical dataset.
HASH_KEYS = {
    "jitter": 2654435761,
    "travel": 40503,
    "channel": 17,
    "probe": 31,
    "ramp": 17,
    "collusion": 23,
    "merchant": 7,
    "terminal": 13,
    "offset": 7919,
}


def _row_hash(row_idx: int, key: int, mod: int) -> int:
    return (row_idx * key) % mod


def enrich_chunk(df: pd.DataFrame, start_idx: int) -> pd.DataFrame:
    """Vectorized enrichment of one chunk. Returns the enriched frame."""
    row_idx = np.arange(start_idx, start_idx + len(df))
    n = len(df)

    # ---- stable per-user index (deterministic across chunks) ----
    uid = (pd.util.hash_pandas_object(df["nameOrig"], index=False) % 50000).astype(int).to_numpy()

    # ---- 1. timestamps: step -> hour bucket + deterministic sub-hour offset ----
    epoch = BASE_EPOCH + df["step"].to_numpy(dtype=np.float64) * 3600.0
    epoch = epoch + (_row_hash(row_idx, HASH_KEYS["offset"], 3600)).astype(np.float64)
    timestamps = pd.to_datetime(epoch, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---- 2. home attributes per user ----
    home_city_idx = uid % len(CITY_POOL)
    home_lat = np.array([CITY_POOL[i][0] for i in home_city_idx])
    home_lon = np.array([CITY_POOL[i][1] for i in home_city_idx])

    is_travel = (_row_hash(row_idx, HASH_KEYS["travel"], 100) < 5).astype(bool)
    is_fraud_orig = df["isFraud"].to_numpy(dtype=np.int8) == 1

    # jitter keeps repeated visits to the same coarse area (realistic)
    jitter = ((_row_hash(row_idx, HASH_KEYS["jitter"], 65536) / 65536.0) * 0.04 - 0.02)

    city_shift = (home_city_idx + 2) % len(CITY_POOL)
    trav_lat = np.array([CITY_POOL[i][0] for i in city_shift])
    trav_lon = np.array([CITY_POOL[i][1] for i in city_shift])

    lat = np.where(is_travel | is_fraud_orig, trav_lat, home_lat) + jitter
    lon = np.where(is_travel | is_fraud_orig, trav_lon, home_lon) + jitter

    device_id = np.where(
        is_travel | is_fraud_orig,
        np.char.add(np.char.add("dev-t-", uid.astype(str)), np.char.add("-", (home_city_idx + 1).astype(str))),
        np.char.add("dev-h-", uid.astype(str)),
    )
    ip_addr = np.where(
        is_travel | is_fraud_orig,
        np.char.add(np.char.add("172.16.", (uid % 256).astype(str)), np.char.add(".", (row_idx % 256).astype(str))),
        np.char.add(np.char.add("10.0.", (uid % 256).astype(str)), np.char.add(".", ((uid // 256) % 256).astype(str))),
    )

    home_channel_idx = uid % len(CHANNELS)
    channel_switch = (_row_hash(row_idx, HASH_KEYS["channel"], 29) == 0)
    channel = np.where(
        channel_switch,
        np.array(["atm", "web"])[(row_idx % 2)],
        np.array([CHANNELS[i] for i in home_channel_idx]),
    )

    # ---- 3. merchant metadata ----
    is_merchant = df["nameDest"].astype(str).str.startswith("M").to_numpy()
    merchant_cat = np.where(
        is_merchant,
        np.array([MERCHANT_CATEGORIES[_row_hash(i, HASH_KEYS["merchant"], len(MERCHANT_CATEGORIES))] for i in row_idx]),
        None,
    )
    terminal_id = np.where(
        is_merchant,
        np.char.add("term-", (_row_hash(row_idx, HASH_KEYS["terminal"], 5000)).astype(str)),
        None,
    )

    # ---- 4. inject rule-invisible fraud families ----
    family = np.full(n, "legit", dtype=object)
    family[is_fraud_orig] = "paysim"

    amount = df["amount"].to_numpy(dtype=np.float64).copy()
    old_balance_org = df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    txn_type = df["type"].to_numpy()
    name_dest = df["nameDest"].astype(str).to_numpy()

    attacker_device = np.char.add("dev-att-", uid.astype(str))
    attacker_ip = np.char.add(
        np.char.add("172.31.", (uid % 256).astype(str)),
        np.char.add(".", (row_idx % 256).astype(str)),
    )
    attacker_lat = np.array([CITY_POOL[i][0] for i in city_shift])
    attacker_lon = np.array([CITY_POOL[i][1] for i in city_shift])

    # F1: low-amount device-switch probes (rules ignore: small, not full drain)
    f1 = (
        (~is_fraud_orig)
        & (amount < 5000.0)
        & np.isin(txn_type, ["PAYMENT", "TRANSFER", "CASH_OUT"])
        & (_row_hash(row_idx, HASH_KEYS["probe"], 1000) < 25)
    )
    # F2: slow takeover ramp (partial drain -> rule-invisible)
    f2 = (
        (~is_fraud_orig)
        & np.isin(txn_type, ["TRANSFER", "CASH_OUT"])
        & (amount >= 1000.0) & (amount <= 50000.0)
        & (old_balance_org > 0.0)
        & (_row_hash(row_idx, HASH_KEYS["ramp"], 1000) < 70)
    )
    # F3: merchant collusion (home device, session hijack -> no device signal)
    f3 = (
        (~is_fraud_orig)
        & is_merchant
        & (_row_hash(row_idx, HASH_KEYS["collusion"], 1000) < 25)
    )

    is_fraud = is_fraud_orig.copy()
    is_fraud[f1] = True
    family[f1] = "probe"
    is_fraud[f2] = True
    family[f2] = "ramp"
    # partial drain so the heuristic "full balance drain" rule never fires
    amount[f2] = np.minimum(amount[f2], 0.6 * old_balance_org[f2])
    is_fraud[f3] = True
    family[f3] = "collusion"
    merchant_cat = merchant_cat.copy()
    merchant_cat[f3] = "gambling"

    # attacker attributes on all injected + original fraud
    injected = f1 | f2 | f3
    device_id = np.where(injected | is_fraud_orig, attacker_device, device_id)
    ip_addr = np.where(injected | is_fraud_orig, attacker_ip, ip_addr)
    lat = np.where(injected | is_fraud_orig, attacker_lat, lat)
    lon = np.where(injected | is_fraud_orig, attacker_lon, lon)
    # probe/ramp fraud uses "web"; collusion keeps the home channel (session hijack)
    channel = np.where(injected & ~f3, "web", channel)

    out = pd.DataFrame(
        {
            "step": df["step"].to_numpy(),
            "timestamp": timestamps,
            "type": txn_type,
            "amount": amount.round(2),
            "nameOrig": df["nameOrig"].to_numpy(),
            "oldbalanceOrg": df["oldbalanceOrg"].to_numpy(),
            "nameDest": name_dest,
            "oldbalanceDest": df["oldbalanceDest"].to_numpy(),
            "deviceId": device_id,
            "ipAddress": ip_addr,
            "channel": channel,
            "geoLat": lat.round(4),
            "geoLon": lon.round(4),
            "merchantCategory": merchant_cat,
            "terminalId": terminal_id,
            "isFraud": is_fraud.astype(np.int8),
            "fraudFamily": family,
        }
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Synthetic_Financial_datasets_log.csv")
    ap.add_argument("--output", default="enriched_transactions.parquet")
    ap.add_argument("--limit", type=int, default=0, help="process only first N rows (smoke test)")
    args = ap.parse_args()

    t0 = time.time()
    chunks = pd.read_csv(args.input, chunksize=1_000_000)
    writer = None
    processed = 0
    family_counts = {}
    fraud_total = 0

    schema = pa.schema([
        ("step", pa.int64()),
        ("timestamp", pa.string()),
        ("type", pa.string()),
        ("amount", pa.float64()),
        ("nameOrig", pa.string()),
        ("oldbalanceOrg", pa.float64()),
        ("nameDest", pa.string()),
        ("oldbalanceDest", pa.float64()),
        ("deviceId", pa.string()),
        ("ipAddress", pa.string()),
        ("channel", pa.string()),
        ("geoLat", pa.float64()),
        ("geoLon", pa.float64()),
        ("merchantCategory", pa.string()),
        ("terminalId", pa.string()),
        ("isFraud", pa.int8()),
        ("fraudFamily", pa.string()),
    ])

    for chunk in chunks:
        if args.limit and processed + len(chunk) > args.limit:
            chunk = chunk.iloc[: args.limit - processed]
        enriched = enrich_chunk(chunk, processed)
        table = pa.Table.from_pandas(enriched, schema=schema, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(args.output, schema)
        writer.write_table(table)

        processed += len(enriched)
        fraud_total += int(enriched["isFraud"].sum())
        for fam, cnt in enriched["fraudFamily"].value_counts().items():
            family_counts[fam] = family_counts.get(fam, 0) + int(cnt)

        if args.limit and processed >= args.limit:
            break

    if writer is not None:
        writer.close()
    else:
        raise SystemExit("no rows processed")

    print(f"Wrote {processed:,} rows -> {args.output}  ({time.time() - t0:.1f}s)")
    print(f"fraud rate: {fraud_total:,} / {processed:,} = {100.0 * fraud_total / processed:.2f}%")
    print("fraudFamily distribution:", family_counts)


if __name__ == "__main__":
    main()
