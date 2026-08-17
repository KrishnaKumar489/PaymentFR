"""
train_model.py
==============
Offline training for the Payment Fraud Detection pipeline.

Replays the enriched dataset through a fast, Redis-free mirror of
`redis_profile` (identical statistics math, monkeypatched membership
lookups) so each transaction is featurized from its PRE-transaction
profile state — the same contract the online `/evaluate` path uses.
No train/serve skew.

Trains:
  1. LightGBM binary classifier (fraud vs legit) with scale_pos_weight
     and threshold tuned on the validation split for max F2 (missed
     fraud is costlier than a false positive).
  2. Isolation Forest anomaly scorer on a stratified subsample, to catch
     novel patterns the labels never taught the classifier.

Outputs (default under models/):
  fraud_model.joblib   - {booster, feature_names, threshold, ...}
  anomaly_model.joblib - {model, raw_min, raw_max, ...}
  metadata.json        - metrics, params, class counts, timestamp

Usage:
    python train_model.py --data enriched_transactions.parquet
    python train_model.py --data enriched_transactions.parquet --limit 120000   # smoke
"""

import argparse
import gc
import json
import os
import time
from bisect import bisect_right
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

import redis_profile
from feature_builder import FeatureBuilder

WINDOW_SIZE = 50
COLD_START_THRESHOLD = 5
RETENTION_SECONDS = 7 * 86400


# ---------------------------------------------------------------------------
# Fast Redis-free profile store (mirrors redis_profile semantics)
# ---------------------------------------------------------------------------
class UserState:
    __slots__ = (
        "amounts", "vel_ts", "vel_amt", "dests", "devices", "ips",
        "channels", "locations", "types", "first_seen", "last_ts",
        "geo_lat", "geo_lon", "geo_ts", "count",
    )

    def __init__(self):
        self.amounts = []
        self.vel_ts = []
        self.vel_amt = []
        self.dests = set()
        self.devices = set()
        self.ips = set()
        self.channels = set()
        self.locations = set()
        self.types = {}
        self.first_seen = None
        self.last_ts = None
        self.geo_lat = None
        self.geo_lon = None
        self.geo_ts = None
        self.count = 0


class FastProfileStore:
    """Stateful per-user store. get_profile() returns the PRE-transaction
    state; update() applies a transaction (mirrors update_profile)."""

    def __init__(self):
        self.users = {}
        self.device_users = {}

    def _u(self, uid):
        u = self.users.get(uid)
        if u is None:
            u = UserState()
            self.users[uid] = u
        return u

    def _empty_profile(self, uid):
        return {
            "userId": uid, "coldStart": True, "totalTxnCount": 0,
            "firstSeenTs": None, "lastTxnTs": None, "accountAgeDays": 0.0,
            "timeSinceLastTxnSec": 86400.0,
            "txnCount1h": 0, "txnCount24h": 0, "txnCount7d": 0,
            "amountSum1h": 0.0, "amountSum24h": 0.0, "amountSum7d": 0.0,
            "uniqueDestCount": 0, "deviceIds": [], "ipAddresses": [],
            "channels": [], "locations": [], "typeCounts": {},
            "lastGeo": None, "geoDistanceKm": 0.0,
            "impliedTravelSpeedKmh": 0.0, "isImpossibleTravel": False,
            "amountStats": None, "isAmountOutlier": None,
        }

    def get_profile(self, uid, check_amount, lat, lon, ts):
        u = self.users.get(uid)
        if u is None:
            return self._empty_profile(uid)

        count = u.count
        cold = count < COLD_START_THRESHOLD
        vel = u.vel_ts
        va = u.vel_amt
        len_vel = len(vel)

        def _count(window):
            return len_vel - bisect_right(vel, ts - window)

        def _sum(window):
            lo = bisect_right(vel, ts - window)
            return round(float(sum(va[lo:])), 2)

        account_age_days = (
            round((ts - u.first_seen) / 86400.0, 2) if u.first_seen is not None else 0.0
        )
        time_since_last = (
            round(max(ts - u.last_ts, 0.0), 2) if u.last_ts is not None else 86400.0
        )

        geo_distance_km = 0.0
        implied_speed_kmh = 0.0
        if (
            lat is not None and lon is not None
            and u.geo_lat is not None and u.geo_lon is not None
        ):
            geo_distance_km = round(
                redis_profile.haversine_distance(u.geo_lat, u.geo_lon, lat, lon), 2
            )
            dt_hours = (
                max(ts - u.geo_ts, 1.0) / 3600.0 if u.geo_ts is not None else 1.0
            )
            implied_speed_kmh = round(geo_distance_km / dt_hours, 2)

        base = {
            "userId": uid, "coldStart": cold, "totalTxnCount": count,
            "firstSeenTs": u.first_seen, "lastTxnTs": u.last_ts,
            "accountAgeDays": account_age_days,
            "timeSinceLastTxnSec": time_since_last,
            "txnCount1h": _count(3600), "txnCount24h": _count(86400),
            "txnCount7d": _count(RETENTION_SECONDS),
            "amountSum1h": _sum(3600), "amountSum24h": _sum(86400),
            "amountSum7d": _sum(RETENTION_SECONDS),
            "uniqueDestCount": len(u.dests),
            "deviceIds": sorted(u.devices), "ipAddresses": sorted(u.ips),
            "channels": sorted(u.channels), "locations": sorted(u.locations),
            "typeCounts": dict(u.types),
            "lastGeo": (
                {"lat": u.geo_lat, "lon": u.geo_lon} if u.geo_lat is not None else None
            ),
            "geoDistanceKm": geo_distance_km,
            "impliedTravelSpeedKmh": implied_speed_kmh,
            "isImpossibleTravel": bool(
                geo_distance_km > 100.0 and implied_speed_kmh > 800.0
            ),
        }
        if cold:
            base["amountStats"] = None
            base["isAmountOutlier"] = None
            return base

        stats = redis_profile._robust_amount_stats(u.amounts)
        base["amountStats"] = stats
        base["isAmountOutlier"] = (
            redis_profile.is_amount_outlier(float(check_amount), stats)
            if check_amount is not None else None
        )
        return base

    def update(self, txn):
        uid = txn["userId"]
        u = self._u(uid)
        amount = float(txn.get("amount", 0.0))
        now = float(txn["_epoch_ts"])

        u.count += 1
        u.amounts.append(amount)
        if len(u.amounts) > WINDOW_SIZE:
            del u.amounts[0]
        u.vel_ts.append(now)
        u.vel_amt.append(amount)
        u.types[txn.get("type", "UNKNOWN")] = u.types.get(txn.get("type", "UNKNOWN"), 0) + 1
        if u.first_seen is None:
            u.first_seen = now
        u.last_ts = now

        lat = txn.get("geoLat")
        lon = txn.get("geoLon")
        if lat is not None and lon is not None:
            u.geo_lat = float(lat)
            u.geo_lon = float(lon)
            u.geo_ts = now

        name_dest = txn.get("nameDest")
        device_id = txn.get("deviceId")
        ip_addr = txn.get("ipAddress")
        channel = txn.get("channel")
        loc_bucket = redis_profile.bucket_location(lat, lon)

        if name_dest:
            u.dests.add(name_dest)
        if device_id:
            u.devices.add(device_id)
            self.device_users.setdefault(device_id, set()).add(uid)
        if ip_addr:
            u.ips.add(ip_addr)
        if channel:
            u.channels.add(channel)
        if loc_bucket:
            u.locations.add(loc_bucket)


def _patch_membership_lookups(store):
    """Route FeatureBuilder's Redis membership calls to the fast store."""
    def fast_known_dest(user_id, name_dest, r=None):
        u = store.users.get(user_id)
        return bool(u and name_dest and name_dest in u.dests)

    def fast_device_users(device_id, r=None):
        return len(store.device_users.get(device_id, ()))

    redis_profile.is_known_destination = fast_known_dest
    redis_profile.get_device_user_count = fast_device_users


def _parse_epoch(ts_str):
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()


# ---------------------------------------------------------------------------
# Sampling: keep every fraud-having user plus active users, capped by rows.
# PaySim has ~2.6M unique customers; replaying all of them in memory is
# wasteful (most have a single cold-start txn, which active users also
# produce). Bounding user count keeps replay memory flat.
# ---------------------------------------------------------------------------
def sample_dataframe(path: str, max_rows: int):
    df = pd.read_parquet(path)
    counts = df["nameOrig"].value_counts()
    fraud_mask = df["isFraud"].to_numpy() == 1
    fraud_users = set(pd.unique(df.loc[fraud_mask, "nameOrig"]))

    keep_any = set(counts[counts >= 2].index) | fraud_users
    if len(keep_any) == 0:
        return df

    meta = pd.DataFrame({"count": counts, "fraud_user": counts.index.isin(fraud_users)})
    meta = meta.sort_values(["fraud_user", "count"], ascending=[False, False])
    cum = meta["count"].cumsum()
    keep = meta.index[cum <= max_rows].tolist()
    if not keep:
        keep = [meta.index[0]]

    subset = df[df["nameOrig"].isin(keep)].copy()
    del df
    return subset


# ---------------------------------------------------------------------------
# Replay: build features per transaction from pre-transaction profile
# ---------------------------------------------------------------------------
def replay_features(df, limit, feature_store_path, log):
    store = FastProfileStore()
    _patch_membership_lookups(store)

    if limit:
        df = df.iloc[:limit].copy()
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    total = len(df)

    writer = None
    feature_names = None
    processed = 0
    buf_vectors = []
    buf_y = []
    buf_ts = []
    buf_family = []
    buf_user = []
    t0 = time.time()

    def flush():
        nonlocal buf_vectors, buf_y, buf_ts, buf_family, buf_user
        if not buf_vectors:
            return
        vecs = np.stack(buf_vectors).astype(np.float32)  # (n, F)
        arrays = [pa.array(vecs[:, i]) for i in range(vecs.shape[1])]
        arrays.append(np.asarray(buf_y, dtype=np.int8))
        arrays.append(np.asarray(buf_ts, dtype=np.float64))
        arrays.append(pa.array(buf_family))
        arrays.append(pa.array(buf_user))
        cols = [f"f{i}" for i in range(vecs.shape[1])] + ["y", "ts", "family", "user"]
        table = pa.table(arrays, names=cols)
        nonlocal writer
        if writer is None:
            writer = pq.ParquetWriter(feature_store_path, table.schema)
        writer.write_table(table)
        buf_vectors, buf_y, buf_ts, buf_family, buf_user = [], [], [], [], []

    for rec in df.itertuples(index=False):
        ts = _parse_epoch(rec.timestamp)
        uid = rec.nameOrig
        txn = {
            "userId": uid,
            "transactionId": f"tr_{processed}",
            "type": rec.type,
            "amount": float(rec.amount),
            "nameOrig": uid,
            "oldbalanceOrg": float(rec.oldbalanceOrg),
            "nameDest": rec.nameDest,
            "oldbalanceDest": float(rec.oldbalanceDest),
            "deviceId": rec.deviceId,
            "ipAddress": rec.ipAddress,
            "channel": rec.channel,
            "geoLat": rec.geoLat,
            "geoLon": rec.geoLon,
            "timestamp": ts,  # epoch float; FeatureBuilder handles both
        }
        profile = store.get_profile(uid, txn["amount"], rec.geoLat, rec.geoLon, ts)
        features = FeatureBuilder.build_features(txn, profile)

        if feature_names is None:
            feature_names = features["featureNames"]
        elif features["featureNames"] != feature_names:
            raise RuntimeError("feature order changed mid-replay")

        buf_vectors.append([features["featureMap"][k] for k in feature_names])
        buf_y.append(int(rec.isFraud))
        buf_ts.append(ts)
        buf_family.append(rec.fraudFamily)
        buf_user.append(uid)

        txn["_epoch_ts"] = ts
        store.update(txn)
        processed += 1

        if len(buf_vectors) >= 250_000:
            flush()
        if processed % 500_000 == 0:
            log(f"  replayed {processed:,}/{total:,} ({time.time() - t0:.0f}s)")
        if limit and processed >= limit:
            break

    flush()
    if writer is not None:
        writer.close()
    log(f"replay done: {processed:,} rows -> {feature_store_path} ({time.time() - t0:.0f}s)")
    return feature_names


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def load_feature_store(path, limit=None):
    pf = pq.ParquetFile(path)
    table = pf.read()
    df = table.to_pandas()
    if limit:
        df = df.iloc[:limit]
    cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["y"].to_numpy(dtype=np.int8)
    ts = df["ts"].to_numpy(dtype=np.float64)
    family = df["family"].to_numpy()
    user = df["user"].to_numpy()
    return X, y, ts, family, user, cols


def _f2(precision, recall, beta=2.0):
    b2 = beta * beta
    denom = b2 * precision + recall
    return np.where(denom > 0, (1 + b2) * precision * recall / denom, 0.0)


def tune_threshold(y_val, prob_val):
    precision, recall, thresholds = precision_recall_curve(y_val, prob_val)
    f2 = _f2(precision[:-1], recall[:-1])
    best = int(np.argmax(f2))
    return float(thresholds[best]), float(f2[best]), precision[best], recall[best]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="enriched_transactions.parquet")
    ap.add_argument("--feature-store", default="models/features.parquet")
    ap.add_argument("--out", default="models")
    ap.add_argument("--limit", type=int, default=0, help="replay only first N rows")
    ap.add_argument("--max-rows", type=int, default=3_000_000,
                    help="cap sampled rows for replay (user sampling)")
    ap.add_argument("--skip-replay", action="store_true",
                    help="reuse the existing --feature-store instead of re-replaying")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = print
    t_start = time.time()

    # UserState objects use __slots__ and contain no reference cycles, so the
    # cyclic GC only adds constant overhead scanning millions of objects as
    # the replay store grows. Refcounting alone is sufficient and much faster.
    gc.disable()

    # 1. Sample + replay (skip when --skip-replay reuses an existing store)
    fs_path = args.feature_store
    semantic_names = None
    if not args.skip_replay:
        log(f"loading + sampling dataset (max {args.max_rows:,} rows)...")
        df = sample_dataframe(args.data, args.max_rows)
        log(f"sampled {len(df):,} rows across {df['nameOrig'].nunique():,} users "
            f"(frauds={int(df['isFraud'].sum()):,})")
        semantic_names = replay_features(df, args.limit, fs_path, log)

    log("loading feature store...")
    X, y, ts, family, user, cols = load_feature_store(fs_path, limit=args.limit)
    log(f"feature matrix: {X.shape}  frauds={int(y.sum()):,} ({100.0 * y.mean():.2f}%)")

    # 2. Time-based split (no leakage: train < val < test in time order)
    order = np.argsort(ts, kind="stable")
    X, y, ts = X[order], y[order], ts[order]
    family, user = family[order], user[order]
    n = len(X)
    n_val = int(n * args.test_fraction)
    n_train = n - 2 * n_val
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_va, y_va = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_te, y_te = X[n_train + n_val :], y[n_train + n_val :]

    neg = int((y_tr == 0).sum())
    pos = int((y_tr == 1).sum())
    log(f"splits -> train {len(X_tr):,} (fraud {pos:,}), val {len(X_va):,}, test {len(X_te):,}")

    # 3. LightGBM
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "scale_pos_weight": neg / max(pos, 1),
        "verbosity": -1,
        "seed": args.seed,
        "n_jobs": -1,
    }
    d_tr = lgb.Dataset(X_tr, label=y_tr)
    d_va = lgb.Dataset(X_va, label=y_va, reference=d_tr)
    log("training LightGBM (early stopping on PR-AUC)...")
    booster = lgb.train(
        params, d_tr, num_boost_round=3000,
        valid_sets=[d_va], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
    )
    best_iter = booster.best_iteration

    prob_va = booster.predict(X_va, num_iteration=best_iter)
    prob_te = booster.predict(X_te, num_iteration=best_iter)

    threshold, val_f2, val_prec, val_rec = tune_threshold(y_va, prob_va)
    log(f"val: PR-AUC={average_precision_score(y_va, prob_va):.4f} "
        f"ROC-AUC={roc_auc_score(y_va, prob_va):.4f} "
        f"best-threshold={threshold:.4f} F2={val_f2:.4f} (P={val_prec:.4f} R={val_rec:.4f})")
    log(f"test: PR-AUC={average_precision_score(y_te, prob_te):.4f} "
        f"ROC-AUC={roc_auc_score(y_te, prob_te):.4f}")

    te_pred = (prob_te >= threshold).astype(int)
    te_prec = float((te_pred & y_te).sum() / max(te_pred.sum(), 1))
    te_rec = float((te_pred & y_te).sum() / max(y_te.sum(), 1))
    log(f"test @threshold={threshold:.4f}: precision={te_prec:.4f} recall={te_rec:.4f}")

    # 4. Isolation Forest (stratified subsample from train)
    rng = np.random.RandomState(args.seed)
    n_if = min(300_000, len(X_tr))
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    # Clamp each stratum to what the train split actually contains so the
    # run never crashes when the fraud rate is unusually high (e.g. --limit
    # smoke runs where sampling keeps fraud users preferentially).
    n_pos = min(int(0.03 * n_if), len(pos_idx))
    n_neg = min(n_if - n_pos, len(neg_idx))
    n_pos = min(n_pos, n_if - n_neg)
    idx = np.concatenate([
        rng.choice(pos_idx, size=n_pos, replace=False),
        rng.choice(neg_idx, size=n_neg, replace=False),
    ])
    log(f"training IsolationForest on {len(idx):,} stratified rows...")
    iforest = IsolationForest(
        n_estimators=200, max_samples=2048, contamination=0.01,
        random_state=args.seed, n_jobs=-1,
    )
    iforest.fit(X_tr[idx])
    raw = iforest.decision_function(X_tr[idx])
    raw_min, raw_max = float(raw.min()), float(raw.max())
    log(f"anomaly raw range on train: [{raw_min:.3f}, {raw_max:.3f}]")

    # 5. Persist. Store the SEMANTIC feature names (txn__amount, ...) rather
    # than the f0..fN store columns so model.py can realign the online
    # pipeline's named vectors (the f-columns map 1:1 to this order).
    if semantic_names is None:
        with open(os.path.join(args.out, "metadata.json")) as _f:
            _prev = json.load(_f)
        semantic_names = _prev.get("feature_names")
    if semantic_names is None:
        raise SystemExit(
            "--skip-replay requires semantic feature names; re-run without it "
            "or retrain from a replay that recorded them."
        )
    model_bundle = {
        "booster": booster,
        "best_iteration": best_iter,
        "feature_names": list(semantic_names),
        "threshold": threshold,
        "anomaly_raw_min": raw_min,
        "anomaly_raw_max": raw_max,
    }
    joblib.dump(model_bundle, os.path.join(args.out, "fraud_model.joblib"))
    joblib.dump(
        {"model": iforest, "raw_min": raw_min, "raw_max": raw_max},
        os.path.join(args.out, "anomaly_model.joblib"),
    )

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "rows": int(n),
        "frauds": int(y.sum()),
        "fraud_rate": round(float(y.mean()), 5),
        "family_counts": {k: int(v) for k, v in zip(*np.unique(family, return_counts=True))},
        "feature_count": len(cols),
        "feature_names": list(semantic_names),
        "best_iteration": int(best_iter),
        "threshold": threshold,
        "val": {"pr_auc": average_precision_score(y_va, prob_va),
                "roc_auc": roc_auc_score(y_va, prob_va),
                "f2": val_f2, "precision": val_prec, "recall": val_rec},
        "test": {"pr_auc": average_precision_score(y_te, prob_te),
                 "roc_auc": roc_auc_score(y_te, prob_te),
                 "precision": te_prec, "recall": te_rec},
        "anomaly_raw_min": raw_min,
        "anomaly_raw_max": raw_max,
        "params": params,
    }
    with open(os.path.join(args.out, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    log(f"artifacts saved to {args.out}/  (total {time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
