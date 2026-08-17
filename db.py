"""
db.py
======
SQLite storage for raw transaction records — the durable "normal data" store.
Redis (see redis_profile.py) holds the fast-access rolling profile instead;
SQLite is for the full transaction history, audit trail, and anything you'll
want to query or export for training later.
"""

import sqlite3
from contextlib import contextmanager

DB_PATH = "fraud.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id      TEXT PRIMARY KEY,
    user_id               TEXT,
    step                   INTEGER,
    ts                      TEXT,
    type                    TEXT,
    amount                  REAL,
    name_orig                TEXT,
    old_balance_org           REAL,
    name_dest                  TEXT,
    old_balance_dest             REAL,
    device_id                     TEXT,
    ip_address                      TEXT,
    channel                          TEXT,
    geo_lat                           REAL,
    geo_lon                            REAL,
    session_id                          TEXT,
    inserted_at                          TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_txn_user_id ON transactions (user_id);
CREATE INDEX IF NOT EXISTS idx_txn_name_orig ON transactions (name_orig);
CREATE INDEX IF NOT EXISTS idx_txn_step ON transactions (step);

CREATE TABLE IF NOT EXISTS evaluations (
    transaction_id     TEXT PRIMARY KEY,
    user_id            TEXT,
    name_orig          TEXT,
    txn_type           TEXT,
    amount             REAL,
    name_dest          TEXT,
    device_id          TEXT,
    decision           TEXT,
    manual_alert_score REAL,
    highest_severity   TEXT,
    fraud_score        REAL,
    anomaly_score      REAL,
    model_threshold    REAL,
    model_available    INTEGER,
    alert_count        INTEGER,
    case_status        TEXT DEFAULT 'open',
    llm_triggered      INTEGER DEFAULT 0,
    risk_level         TEXT,
    final_decision     TEXT,
    auth_mechanism     TEXT,
    llm_reasoning      TEXT,
    user_facing_message TEXT,
    investigator_notes  TEXT,
    llm_latency_ms     REAL,
    created_at         REAL
);
CREATE INDEX IF NOT EXISTS idx_eval_created ON evaluations (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_eval_user ON evaluations (user_id);

CREATE TABLE IF NOT EXISTS alerts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT,
    user_id        TEXT,
    rule_id        TEXT,
    rule_name      TEXT,
    category       TEXT,
    severity       TEXT,
    action         TEXT,
    reason         TEXT,
    details        TEXT,
    status         TEXT DEFAULT 'open',
    created_at     REAL
);
CREATE INDEX IF NOT EXISTS idx_alert_txn ON alerts (transaction_id);
CREATE INDEX IF NOT EXISTS idx_alert_status ON alerts (status);
CREATE INDEX IF NOT EXISTS idx_alert_severity ON alerts (severity);
"""


def init_db(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    
    # Auto-migration for existing SQLite files to add LLM columns if missing
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(evaluations)")
    existing_cols = {row[1] for row in cursor.fetchall()}
    
    new_cols = [
        ("llm_triggered", "INTEGER DEFAULT 0"),
        ("risk_level", "TEXT"),
        ("final_decision", "TEXT"),
        ("auth_mechanism", "TEXT"),
        ("llm_reasoning", "TEXT"),
        ("user_facing_message", "TEXT"),
        ("investigator_notes", "TEXT"),
        ("llm_latency_ms", "REAL"),
    ]
    for col_name, col_type in new_cols:
        if col_name not in existing_cols:
            try:
                cursor.execute(f"ALTER TABLE evaluations ADD COLUMN {col_name} {col_type}")
            except Exception:
                pass
                
    conn.commit()
    conn.close()


@contextmanager
def get_conn(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def insert_transaction(txn: dict, db_path: str = DB_PATH):
    """Insert one transaction. Uses INSERT OR IGNORE so re-processing the
    same Kafka message twice (e.g. after a consumer restart) doesn't error."""
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO transactions (
                transaction_id, user_id, step, ts, type, amount, name_orig,
                old_balance_org, name_dest, old_balance_dest,
                device_id, ip_address, channel, geo_lat, geo_lon, session_id
            ) VALUES (
                :transactionId, :userId, :step, :timestamp, :type, :amount, :nameOrig,
                :oldbalanceOrg, :nameDest, :oldbalanceDest,
                :deviceId, :ipAddress, :channel, :geoLat, :geoLon, :sessionId
            )
            """,
            _with_defaults(txn),
        )


def get_transactions_for_account(name_orig: str, limit: int = 50, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM transactions
            WHERE name_orig = ?
            ORDER BY step DESC, inserted_at DESC
            LIMIT ?
            """,
            (name_orig, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_transactions_for_user(user_id: str, limit: int = 50, db_path: str = DB_PATH):
    """Same as get_transactions_for_account but keyed on user_id — useful
    once user_id diverges from name_orig (e.g. one user with multiple
    linked accounts)."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM transactions
            WHERE user_id = ?
            ORDER BY step DESC, inserted_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Evaluations (every /evaluate call — powers the real-time monitor feed)
# ---------------------------------------------------------------------------

def insert_evaluation(ev: dict, db_path: str = DB_PATH):
    ev_data = {
        "llm_triggered": 0,
        "risk_level": "NONE",
        "final_decision": ev.get("decision", "ALLOW"),
        "auth_mechanism": "NONE",
        "llm_reasoning": None,
        "user_facing_message": None,
        "investigator_notes": None,
        "llm_latency_ms": 0.0,
        "case_status": "open",
        **ev,
    }
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO evaluations (
                transaction_id, user_id, name_orig, txn_type, amount, name_dest,
                device_id, decision, manual_alert_score, highest_severity,
                fraud_score, anomaly_score, model_threshold, model_available,
                alert_count, case_status, llm_triggered, risk_level, final_decision,
                auth_mechanism, llm_reasoning, user_facing_message, investigator_notes,
                llm_latency_ms, created_at
            ) VALUES (
                :transaction_id, :user_id, :name_orig, :txn_type, :amount, :name_dest,
                :device_id, :decision, :manual_alert_score, :highest_severity,
                :fraud_score, :anomaly_score, :model_threshold, :model_available,
                :alert_count, :case_status, :llm_triggered, :risk_level, :final_decision,
                :auth_mechanism, :llm_reasoning, :user_facing_message, :investigator_notes,
                :llm_latency_ms, :created_at
            )
            """,
            ev_data,
        )


def recent_evaluations(limit: int = 50, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM evaluations ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_evaluation(transaction_id: str, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM evaluations WHERE transaction_id = ?",
            (transaction_id,),
        ).fetchone()
        return dict(row) if row else None


def set_case_status(transaction_id: str, status: str, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "UPDATE evaluations SET case_status = ? WHERE transaction_id = ?",
            (status, transaction_id),
        )
        return cur.rowcount > 0


def monitor_summary(db_path: str = DB_PATH):
    """KPI rollup for the real-time monitoring tab."""
    with get_conn(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM evaluations").fetchone()["c"]
        open_alerts = conn.execute(
            "SELECT COUNT(*) AS c FROM alerts WHERE status = 'open'"
        ).fetchone()["c"]
        crit_open = conn.execute(
            "SELECT COUNT(*) AS c FROM alerts WHERE status = 'open' AND severity IN ('CRITICAL','HIGH')"
        ).fetchone()["c"]
        by_decision = {
            r["decision"]: r["c"]
            for r in conn.execute(
                "SELECT decision, COUNT(*) AS c FROM evaluations GROUP BY decision"
            ).fetchall()
        }
        avg = conn.execute(
            "SELECT AVG(fraud_score) AS f, AVG(anomaly_score) AS a FROM evaluations"
        ).fetchone()
        return {
            "total_evaluated": total,
            "open_alerts": open_alerts,
            "critical_open_alerts": crit_open,
            "by_decision": by_decision,
            "avg_fraud_score": round(avg["f"] or 0.0, 2),
            "avg_anomaly_score": round(avg["a"] or 0.0, 2),
        }


# ---------------------------------------------------------------------------
# Alerts (persisted triage queue — alert management)
# ---------------------------------------------------------------------------

def insert_alert(a: dict, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO alerts (
                transaction_id, user_id, rule_id, rule_name, category, severity,
                action, reason, details, status, created_at
            ) VALUES (
                :transaction_id, :user_id, :rule_id, :rule_name, :category, :severity,
                :action, :reason, :details, 'open', :created_at
            )
            """,
            a,
        )
        return cur.lastrowid


def list_alerts(status=None, severity=None, limit=100, offset=0, db_path: str = DB_PATH):
    where, params = [], []
    if status:
        where.append("status = ?")
        params.append(status)
    if severity:
        where.append("severity = ?")
        params.append(severity)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    with get_conn(db_path) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) AS c FROM alerts{clause}", params
        ).fetchone()["c"]
        rows = conn.execute(
            f"""SELECT * FROM alerts{clause}
               ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""",
            params + [limit, offset],
        ).fetchall()
        stats = {
            r["status"]: r["c"]
            for r in conn.execute(
                "SELECT status, COUNT(*) AS c FROM alerts GROUP BY status"
            ).fetchall()
        }
        sev = {
            r["severity"]: r["c"]
            for r in conn.execute(
                "SELECT severity, COUNT(*) AS c FROM alerts WHERE status = 'open' GROUP BY severity"
            ).fetchall()
        }
        return {
            "items": [dict(r) for r in rows],
            "total": total,
            "stats": {"status": stats, "open_by_severity": sev},
        }


def update_alert_status(alert_id: int, status: str, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "UPDATE alerts SET status = ? WHERE id = ?", (status, alert_id)
        )
        return cur.rowcount > 0


def get_alerts_for_transaction(transaction_id: str, db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM alerts WHERE transaction_id = ? ORDER BY severity DESC, id",
            (transaction_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_stats(db_path: str = DB_PATH):
    with get_conn(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM transactions").fetchone()["c"]
        accounts = conn.execute(
            "SELECT COUNT(DISTINCT name_orig) AS c FROM transactions"
        ).fetchone()["c"]
        return {"total_transactions": total, "unique_accounts": accounts}


def _with_defaults(txn: dict) -> dict:
    """Fill optional fields with None so the parameterised INSERT never
    KeyErrors on a transaction that didn't include device/geo/session data.
    userId defaults to nameOrig when the source system doesn't have a
    separate user identity (e.g. raw PaySim data) — swap in a real
    user-mapping lookup here once you have one (e.g. one user owning
    several accounts)."""
    defaults = {
        "userId": txn.get("nameOrig"),
        "deviceId": None, "ipAddress": None, "channel": None,
        "geoLat": None, "geoLon": None, "sessionId": None,
    }
    return {**defaults, **txn}
