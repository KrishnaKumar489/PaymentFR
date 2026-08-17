# Payment Fraud Detection Pipeline with Gemini LLM Arbiter

Real-time feature engineering, behavioral user/device profiling, a manual heuristic alert engine, trained **LightGBM + IsolationForest** scoring, and an **LLM Arbiter (Google Gemini)** for contextual risk arbitration, plain-English explanations, and adaptive step-up authentication.

---

## 🏗️ Architecture Flowchart

```text
                                  PAYMENT
                                     │
                                     ▼
                              ┌─────────────┐
                              │   FastAPI   │
                              └──────┬──────┘
                                     │
                                     ▼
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
                                    │
                      ┌─────────────┴─────────────┐
                      ▼                           ▼
             Heuristic Rule Engine      LightGBM + IsolationForest
             (Manual Fraud Alerts)         (ML Scoring 0-100)
                      │                           │
                      └─────────────┬─────────────┘
                                    │
                           Any risk flagged?
                           (Rule != ALLOW OR ML >= threshold)
                                    │
                     ┌──────────────┴──────────────┐
                     │ NO                          │ YES
                     ▼                             ▼
              Instant Approval            ┌─────────────────┐
                  (ALLOW)                 │   LLM Arbiter   │
                                          │ (Google Gemini) │
                                          └────────┬────────┘
                                                   │
                                     ┌─────────────┴─────────────┐
                                     ▼                           ▼
                             Risk Level & Action         Explainability Notes
                             • LOW  -> SMS OTP           • Customer Notification
                             • MED  -> App Push / Bio    • Forensic Audit Trail
                             • HIGH -> BLOCK
                             • CRIT -> Lockdown
```

---

## 🧩 Components Built

### 0. **LLM Risk Arbiter & Adaptive Authentication** ([`llm_arbiter.py`](file:///C:/Users/krishna/Desktop/Pyhton/FraudDetection/llm_arbiter.py))
- **Gating Filter**: Triggered only when a transaction is flagged by Heuristics or elevated ML scores (bypasses 95%+ of clean traffic for sub-15ms speed).
- **Context Fusion**: Synthesizes the transaction, user historical baseline, rule triggers, and ML probabilities.
- **Adaptive Action Matrix**:
  - `LOW` Risk $\rightarrow$ `STEP_UP_AUTH` via `OTP_SMS` (One-time password to mobile).
  - `MEDIUM` Risk $\rightarrow$ `STEP_UP_AUTH` via `APP_PUSH_VERIFICATION` (Push prompt or biometrics on registered device).
  - `HIGH` / `CRITICAL` Risk $\rightarrow$ Immediate `HARD_BLOCK`.
- **Explainability**: Generates customer-friendly explanation copy and deep forensic audit notes for investigators.
- **Safety Guardrail**: Enforces a strict floor preventing the LLM from downgrading critical deterministic violations (e.g. impossible travel $>800\text{ km/h}$).
- **Zero-Dependency Direct Integration**: Direct HTTPS requests via `httpx` to Google Gemini (`gemini-1.5-flash`), with deterministic fallback if offline or no key provided. Paste your key in `llm_arbiter.py` or set `GEMINI_API_KEY`.

### 0. **ML Training Pipeline** ([`enrich_dataset.py`](file:///C:/Users/krishna/Desktop/Pyhton/hex/enrich_dataset.py) → [`train_model.py`](file:///C:/Users/krishna/Desktop/Pyhton/hex/train_model.py) → [`model.py`](file:///C:/Users/krishna/Desktop/Pyhton/hex/model.py))
Offline training that turns the PaySim dataset into a model that the API serves:
- **`enrich_dataset.py`** re-timestamps PaySim's hourly `step` into sub-minute timestamps, injects realistic device / IP / channel / geo attributes (with a home-vs-travel pattern per user), adds merchant metadata, and injects **3 rule-invisible fraud families** (`probe`, `ramp`, `collusion`) that the heuristic engine cannot catch — so the ML stage demonstrably adds value. Output: `enriched_transactions.parquet`.
- **`train_model.py`** replays the enriched dataset through a Redis-free mirror of `redis_profile` so each transaction is featurized from its **pre-transaction** profile state (no train/serve skew), then trains:
  - **LightGBM** binary classifier with `scale_pos_weight` and a threshold tuned on the validation split for max **F2** (missed fraud is costlier than a false positive).
  - **Isolation Forest** anomaly scorer on a stratified subsample, to catch novel patterns the labels never taught the classifier.
- **`model.py`** loads the artifacts once at FastAPI startup (`models/fraud_model.joblib`, `models/anomaly_model.joblib`, `models/metadata.json`) and scores a pipeline feature vector into `fraudScore` (0-100) and `anomalyScore` (0-100). If artifacts are missing the API degrades gracefully to rules-only (`modelAvailable: false`).

Training artifacts are produced with:
```bash
# 1. Enrich the PaySim CSV (already done for this repo)
python enrich_dataset.py --input Synthetic_Financial_datasets_log.csv --output enriched_transactions.parquet

# 2. Replay features + train (full: ~3M sampled rows, ~30-60 min)
python train_model.py --data enriched_transactions.parquet --out models

# Smoke test (fast, validates the whole path)
python train_model.py --data enriched_transactions.parquet --limit 150000 --max-rows 150000 --out models
```


### 1. **User & Device Behavioral Profile Store** ([`redis_profile.py`](file:///C:/Users/krishna/Desktop/Pyhton/hex/redis_profile.py))
Maintains rolling state in Redis (with automatic in-memory fallback):
- **Velocity**:
  - `txnCount1h`, `txnCount24h`, `txnCount7d` (ZCOUNT on timestamped sorted sets)
  - `amountSum1h`, `amountSum24h`, `amountSum7d` (sliding window amount volume tracking)
  - `timeSinceLastTxnSec` ($\Delta t$ elapsed since previous transaction)
- **History**:
  - `coldStart`: Flagged when user has $<5$ transactions
  - Sliding window of 50 amounts with **Median, IQR ($Q_3 - Q_1$), and Trimmed Mean** (outlier-resistant baseline)
  - `isAmountOutlier`: Tukey's fence test ($amount > Q_3 + 1.5 \times IQR$)
  - `amountDeviation`: Normalized score $(amount - trimmedMean) / (IQR + 1.0)$
  - `accountAgeDays`, lifetime transaction count, and transaction type breakdown
- **Destinations**:
  - `uniqueDestCount`: Count of unique beneficiaries
  - `isKnownDestination`: Membership test (`SISMEMBER`)
- **Device & Network Behavior**:
  - Historical sets of known `deviceIds`, `ipAddresses`, `channels`, and coarse location grid cells (~11km)
  - `geoDistanceKm`: Haversine distance from previous transaction coordinates
  - `impliedTravelSpeedKmh`: Speed of travel ($\text{distance} / \Delta t$)
  - `isImpossibleTravel`: Detected when distance $>100\text{ km}$ and speed $>800\text{ km/h}$
  - `device_user_count`: Multi-user device tracking for device farms and fraud rings

---

### 2. **Feature Builder Engine** ([`feature_builder.py`](file:///C:/Users/krishna/Desktop/Pyhton/hex/feature_builder.py))
Constructs 3 distinct feature groups and flattens them into a clean 1D numeric vector for XGBoost/LightGBM:
- **Transaction Features**: `amount`, `log_amount`, `old_balance_org`, `old_balance_dest`, `balance_drain_ratio`, `is_full_balance_drain`, `type_*` one-hot encoding, `is_high_risk_type`, `hour_of_day`, `is_night_txn`, `day_of_week`, `is_weekend`.
- **User Behavior Features**:
  - **Velocity**: `txn_count_1h`, `txn_count_24h`, `txn_count_7d`, `amount_sum_1h`, `amount_sum_24h`, `amount_sum_7d`, `velocity_1h_to_24h_ratio`, `amount_velocity_1h_to_24h_ratio`, `time_since_last_txn_sec`.
  - **History**: `cold_start`, `account_age_days`, `total_txn_count`, `median_amount`, `iqr_amount`, `trimmed_mean_amount`, `amount_to_median_ratio`, `amount_deviation_score`, `is_amount_outlier`, `hist_transfer_ratio`, `hist_cash_out_ratio`.
  - **Destinations**: `unique_dest_count`, `is_new_destination`, `is_new_dest_high_amount`.
- **Device Behavior Features**: `known_devices_count`, `is_new_device`, `is_new_ip`, `is_new_channel`, `is_new_location`, `geo_distance_km`, `implied_speed_kmh`, `is_impossible_travel`, `device_user_count`, `is_shared_device`.

---

### 3. **Manual Heuristic Alert Engine** ([`alerts.py`](file:///C:/Users/krishna/Desktop/Pyhton/hex/alerts.py))
Evaluates hard rules and policy thresholds before / alongside the ML model:
| Rule ID | Rule Name | Category | Severity | Action | Trigger Condition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `RULE_GEO_001` | **Impossible Travel Velocity** | `DEVICE_LOCATION` | `CRITICAL` | `BLOCK` | Speed $> 800\text{ km/h}$ over $>100\text{ km}$ |
| `RULE_DEV_002` | **Full Balance Drain on New Device** | `DEVICE_BALANCE` | `CRITICAL` | `BLOCK` | New device + Full balance drained via TRANSFER/CASH_OUT |
| `RULE_BAL_001` | **Zero Balance Drain Attempt** | `BALANCE_INTEGRITY` | `CRITICAL` | `BLOCK` | Origin balance is $\$0.00$ on outbound debit/transfer |
| `RULE_VEL_001` | **Rapid Transaction Velocity** | `VELOCITY` | `HIGH` | `REVIEW` | $\ge 5$ transactions in the last 1 hour |
| `RULE_VEL_002` | **High-Volume Velocity Drain** | `VELOCITY` | `HIGH` | `REVIEW` | Cumulative 1h volume $\ge \$50,000$ |
| `RULE_DEV_003` | **Spending Outlier on New Device** | `DEVICE_AMOUNT` | `HIGH` | `REVIEW` | New device + amount exceeds user's IQR upper fence |
| `RULE_DST_001` | **High-Value First-Time Beneficiary** | `DESTINATION` | `MEDIUM` | `REVIEW` | First-time destination + amount $\ge \$20,000$ |
| `RULE_DEV_004` | **Shared Device Multi-Account** | `DEVICE_LOCATION` | `HIGH` | `REVIEW` | Device used by $\ge 3$ distinct accounts (fraud ring) |
| `RULE_CLD_001` | **Cold Start High-Exposure Transaction** | `COLD_START` | `MEDIUM` | `REVIEW` | New account ($<5$ txns) transferring $\ge \$50,000$ |

---

## 🚀 Quickstart & API Endpoints

### 1. Run Tests
```bash
python -m unittest test_pipeline.py -v
python -m unittest test_api.py -v
```

### 2. Start the FastAPI Service
```bash
uvicorn main:app --reload --port 8000
```

### 3. Evaluate a Payment Transaction (Features + Manual Alerts + ML Vector)
```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "type": "TRANSFER",
    "amount": 181000,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 181000,
    "nameDest": "C1666544295",
    "oldbalanceDest": 0,
    "deviceId": "device-unknown-99",
    "ipAddress": "198.51.100.24",
    "channel": "web",
    "geoLat": 28.6139,
    "geoLon": 77.2090
  }'
```

**Response:**
```json
{
  "transactionId": "3b2c12ef-...",
  "userId": "C1231006815",
  "decision": "BLOCK",
  "manualAlertScore": 100,
  "highestSeverity": "CRITICAL",
  "alerts": [
    {
      "ruleId": "RULE_DEV_002",
      "ruleName": "Full Balance Drain on New Device",
      "category": "DEVICE_BALANCE",
      "severity": "CRITICAL",
      "action": "BLOCK",
      "reason": "Entire account balance ($181,000.00) is being drained via TRANSFER from an unrecognized device (device-unknown-99)."
    }
  ],
  "featureSummary": {
    "transaction": { "amount": 181000.0, "is_full_balance_drain": 1, ... },
    "userBehavior": { "velocity": { "txn_count_1h": 0, ... }, "history": { ... }, "destinations": { ... } },
    "deviceBehavior": { "is_new_device": 1, "is_new_ip": 1, ... }
  },
  "featureVector": [181000.0, 12.1063, 181000.0, ...],
  "featureNames": ["txn__amount", "txn__log_amount", ...],
  "modelInputReady": true,
  "fraudScore": 96.42,
  "anomalyScore": 88.10,
  "modelThreshold": 0.19,
  "modelAvailable": true,
  "nextStep": "Decision fusion: manual rules (BLOCK authority) + ML fraud/anomaly scores"
}
```

### 4. Extract ML Features
```bash
curl -X POST http://localhost:8000/features \
  -H "Content-Type: application/json" \
  -d '{
    "type": "PAYMENT",
    "amount": 95.50,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 5000.0,
    "nameDest": "M987654",
    "oldbalanceDest": 0.0
  }'
```

### 5. Inspect Rolling Profile
```bash
curl "http://localhost:8000/profile/C1231006815?amount=2500"
```

### 6. Web Dashboard (`static/`)
A dependency-free single-page dashboard served by the API itself — no build step, no
Node, no CORS config:
- **Monitor** — real-time stream of scored transactions (auto-refreshes every 2s)
  with live KPI cards (blocked / review / allowed, open alerts, avg scores). Every
  `/evaluate` call is persisted and appears here immediately.
- **Simulator** — submit a transaction, see the fused verdict (ALLOW / REVIEW / BLOCK),
  the LightGBM `fraudScore` / IsolationForest `anomalyScore` gauges, and every triggered
  rule alert. Presets demo the classic fraud scenarios; *Add to history* posts to
  `/ingest` so velocity / destination / device-novelty rules become observable.
- **Alerts** — persistent triage queue: every triggered alert is stored (SQLite),
  filterable by status (open / acknowledged / resolved) and severity, with
  acknowledge / resolve actions (`/alerts`, `POST /alerts/{id}/status`).
- **Investigation** — per-transaction case view from the monitor feed or any alert:
  verdict, both model scores, the full alert set, the user's profile snapshot, related
  ingested transactions, and a case-status lifecycle (open → investigating → closed)
  via `/evaluations/{id}` and `POST /evaluations/{id}/status`.
- **User Profile** — live rolling behavioral profile per account (`/profile/{user_id}`).
- **Stats** — ingestion counts and per-account transaction history.

```bash
# Dashboard lives at the API root:
curl http://localhost:8000/
```
