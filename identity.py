"""
identity.py
============
Single source of truth for resolving a transaction's user_id. Both
consumer.py (writing to SQLite/Redis) and main.py (the /score endpoint,
reading from Redis before anything is written) import this, so a
transaction is never scored under a different identity than the one it's
eventually stored under.
"""


def resolve_user_id(txn: dict) -> str:
    """Defaults to nameOrig since PaySim has no separate user identity.
    Swap in a real account -> user_id lookup here once you have one (e.g.
    for users who own multiple accounts)."""
    return txn.get("userId") or txn["nameOrig"]
