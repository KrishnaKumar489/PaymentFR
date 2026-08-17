"""
redis_profile.py
==================
Maintains rolling behavioral profiles per USER in Redis:
  - Velocity (1h / 24h / 7d txn counts and amount sums)
  - Amount history (sliding window of last 50 transactions with Median, IQR, Trimmed Mean)
  - Destination history (set of destination accounts, unique count, novelty)
  - Device & Network behavior (known devices, IPs, channels, location grid buckets,
    device sharing across users, geo-distance & implied travel speed).

Key Design Choices:
  1. Amount stats use sliding-window Median/IQR instead of a lifetime mean, so
     one-off spikes do not permanently skew the baseline.
  2. Velocity tracks both transaction frequency (count) and transaction volume (amount sum).
  3. Device & network tracking tracks novelty (isNewDevice, isNewIp, etc.) and
     cross-user device sharing (detecting fraud rings/device farms).
  4. Geolocation tracks coarse grid cells and last known GPS coordinates for
     Haversine distance and implied travel speed (impossible travel detection).
  5. Includes an in-memory fallback client so the pipeline can operate seamlessly
     even if Redis/Docker is temporarily unavailable in dev/test environments.
"""

import math
import time
from typing import Dict, List, Optional, Set, Tuple

import redis

REDIS_HOST = "127.0.0.1"
REDIS_PORT = 6379

COLD_START_THRESHOLD = 5     # fewer than this many prior transactions = cold start
WINDOW_SIZE = 50              # size of sliding window for median/IQR amount stats
LOCATION_BUCKET_DECIMALS = 1  # ~11km grid cells (1 decimal degree)

VELOCITY_WINDOWS = {
    "1h": 3600,
    "24h": 86400,
    "7d": 7 * 86400,
}
VELOCITY_RETENTION_SECONDS = VELOCITY_WINDOWS["7d"]


# ---------------------------------------------------------------------------
# In-Memory Fallback Client (Mock Redis) for Dev/Test Environments
# ---------------------------------------------------------------------------
class _InMemoryRedis:
    """Lightweight in-memory dictionary-based Redis mock for zero-dependency
    local development, unit testing, and fallback when Docker is offline."""

    def __init__(self):
        self._hashes: Dict[str, Dict[str, str]] = {}
        self._lists: Dict[str, List[str]] = {}
        self._sets: Dict[str, Set[str]] = {}
        self._zsets: Dict[str, Dict[str, float]] = {}

    def ping(self) -> bool:
        return True

    def hgetall(self, key: str) -> Dict[str, str]:
        return dict(self._hashes.get(key, {}))

    def hset(self, key: str, mapping: Dict[str, any] = None, **kwargs) -> int:
        if key not in self._hashes:
            self._hashes[key] = {}
        data = mapping or kwargs
        for k, v in data.items():
            self._hashes[key][str(k)] = str(v)
        return len(data)

    def lpush(self, key: str, *values) -> int:
        if key not in self._lists:
            self._lists[key] = []
        for v in values:
            self._lists[key].insert(0, str(v))
        return len(self._lists[key])

    def ltrim(self, key: str, start: int, end: int) -> bool:
        if key in self._lists:
            if end == -1:
                self._lists[key] = self._lists[key][start:]
            else:
                self._lists[key] = self._lists[key][start : end + 1]
        return True

    def lrange(self, key: str, start: int, end: int) -> List[str]:
        if key not in self._lists:
            return []
        if end == -1:
            return self._lists[key][start:]
        return self._lists[key][start : end + 1]

    def zadd(self, key: str, mapping: Dict[str, float]) -> int:
        if key not in self._zsets:
            self._zsets[key] = {}
        count = 0
        for member, score in mapping.items():
            if str(member) not in self._zsets[key]:
                count += 1
            self._zsets[key][str(member)] = float(score)
        return count

    def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        if key not in self._zsets:
            return 0
        to_del = [m for m, s in self._zsets[key].items() if min_score <= s <= max_score]
        for m in to_del:
            del self._zsets[key][m]
        return len(to_del)

    def zcount(self, key: str, min_score: float, max_score: float) -> int:
        if key not in self._zsets:
            return 0
        return sum(1 for s in self._zsets[key].values() if min_score <= s <= max_score)

    def zrangebyscore(self, key: str, min_score: float, max_score: float) -> List[str]:
        if key not in self._zsets:
            return []
        matching = [
            (m, s) for m, s in self._zsets[key].items() if min_score <= s <= max_score
        ]
        matching.sort(key=lambda x: x[1])
        return [m for m, _ in matching]

    def expire(self, key: str, seconds: int) -> bool:
        return True

    def sadd(self, key: str, *members) -> int:
        if key not in self._sets:
            self._sets[key] = set()
        count = 0
        for m in members:
            if m is not None:
                if str(m) not in self._sets[key]:
                    count += 1
                self._sets[key].add(str(m))
        return count

    def smembers(self, key: str) -> Set[str]:
        return set(self._sets.get(key, set()))

    def sismember(self, key: str, member: str) -> bool:
        if member is None:
            return False
        return str(member) in self._sets.get(key, set())

    def scard(self, key: str) -> int:
        return len(self._sets.get(key, set()))

    def pipeline(self):
        return _InMemoryPipeline(self)

    def flushall(self):
        self._hashes.clear()
        self._lists.clear()
        self._sets.clear()
        self._zsets.clear()


class _InMemoryPipeline:
    def __init__(self, client: _InMemoryRedis):
        self._client = client
        self._calls = []

    def lpush(self, key: str, *values):
        self._calls.append(lambda: self._client.lpush(key, *values))
        return self

    def ltrim(self, key: str, start: int, end: int):
        self._calls.append(lambda: self._client.ltrim(key, start, end))
        return self

    def zadd(self, key: str, mapping: Dict[str, float]):
        self._calls.append(lambda: self._client.zadd(key, mapping))
        return self

    def zremrangebyscore(self, key: str, min_score: float, max_score: float):
        self._calls.append(lambda: self._client.zremrangebyscore(key, min_score, max_score))
        return self

    def expire(self, key: str, seconds: int):
        self._calls.append(lambda: self._client.expire(key, seconds))
        return self

    def hset(self, key: str, mapping: Dict[str, any] = None, **kwargs):
        self._calls.append(lambda: self._client.hset(key, mapping=mapping, **kwargs))
        return self

    def sadd(self, key: str, *members):
        self._calls.append(lambda: self._client.sadd(key, *members))
        return self

    def execute(self):
        results = [c() for c in self._calls]
        self._calls.clear()
        return results


_in_memory_instance = _InMemoryRedis()
_cached_redis_client = None
_last_redis_check_ts = 0.0
_redis_available = False


def _client() -> any:
    """Connect to Redis, falling back to the in-memory mock if Redis is unreachable."""
    global _cached_redis_client, _last_redis_check_ts, _redis_available
    now = time.time()

    # Re-check physical Redis at most once every 10 seconds if it was down
    if _cached_redis_client is not None and _redis_available:
        return _cached_redis_client

    if (now - _last_redis_check_ts) < 10.0 and not _redis_available:
        return _in_memory_instance

    _last_redis_check_ts = now
    try:
        r = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            decode_responses=True,
            socket_connect_timeout=0.1,
            socket_timeout=0.1,
        )
        r.ping()
        _cached_redis_client = r
        _redis_available = True
        return r
    except Exception:
        _redis_available = False
        return _in_memory_instance


def get_in_memory_client() -> _InMemoryRedis:
    """Explicitly access the in-memory fallback client."""
    return _in_memory_instance


# ---------------------------------------------------------------------------
# Geolocation & Statistics Utilities
# ---------------------------------------------------------------------------
def bucket_location(lat: Optional[float], lon: Optional[float]) -> Optional[str]:
    """Coarse-grain lat/lon coordinates into a ~11km repeatable grid-cell string."""
    if lat is None or lon is None:
        return None
    try:
        return f"{round(float(lat), LOCATION_BUCKET_DECIMALS)}_{round(float(lon), LOCATION_BUCKET_DECIMALS)}"
    except (ValueError, TypeError):
        return None


def haversine_distance(
    lat1: Optional[float],
    lon1: Optional[float],
    lat2: Optional[float],
    lon2: Optional[float],
) -> float:
    """Calculate great-circle distance between two GPS coordinates in kilometers."""
    if lat1 is None or lon1 is None or lat2 is None or lon2 is None:
        return 0.0
    try:
        lat1, lon1, lat2, lon2 = float(lat1), float(lon1), float(lat2), float(lon2)
        R = 6371.0
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (
            math.sin(dlat / 2.0) ** 2
            + math.cos(math.radians(lat1))
            * math.cos(math.radians(lat2))
            * math.sin(dlon / 2.0) ** 2
        )
        c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
        return R * c
    except (ValueError, TypeError):
        return 0.0


def _percentile(sorted_vals: List[float], pct: float) -> float:
    """Linear-interpolation percentile over a sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    idx = pct * (n - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return sorted_vals[int(idx)]
    frac = idx - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _robust_amount_stats(amounts: List[float]) -> Dict[str, float]:
    """Computes median, IQR, and trimmed mean over the sliding window."""
    if not amounts:
        return {
            "medianAmount": 0.0,
            "iqrLow": 0.0,
            "iqrHigh": 0.0,
            "iqr": 0.0,
            "trimmedMeanAmount": 0.0,
            "outlierBoundLow": 0.0,
            "outlierBoundHigh": 0.0,
        }

    sorted_vals = sorted(float(a) for a in amounts)
    median = _percentile(sorted_vals, 0.5)
    q1 = _percentile(sorted_vals, 0.25)
    q3 = _percentile(sorted_vals, 0.75)
    iqr = max(q3 - q1, 0.0)
    low_bound = q1 - 1.5 * iqr
    high_bound = q3 + 1.5 * iqr

    trimmed_vals = [v for v in sorted_vals if low_bound <= v <= high_bound]
    trimmed_mean = sum(trimmed_vals) / len(trimmed_vals) if trimmed_vals else median

    return {
        "medianAmount": round(median, 2),
        "iqrLow": round(q1, 2),
        "iqrHigh": round(q3, 2),
        "iqr": round(iqr, 2),
        "trimmedMeanAmount": round(trimmed_mean, 2),
        "outlierBoundLow": round(max(low_bound, 0.0), 2),
        "outlierBoundHigh": round(high_bound, 2),
    }


def is_amount_outlier(amount: float, stats: Optional[Dict[str, float]]) -> bool:
    """Checks whether the amount falls outside the IQR-based fences."""
    if stats is None or not stats:
        return False
    return amount < stats["outlierBoundLow"] or amount > stats["outlierBoundHigh"]


# ---------------------------------------------------------------------------
# Membership and Lookup Queries (Read-Only)
# ---------------------------------------------------------------------------
def is_known_destination(user_id: str, name_dest: Optional[str], r: any = None) -> bool:
    if not name_dest:
        return False
    r = r or _client()
    return bool(r.sismember(f"dests:{user_id}", name_dest))


def is_known_device(user_id: str, device_id: Optional[str], r: any = None) -> bool:
    if not device_id:
        return False
    r = r or _client()
    return bool(r.sismember(f"devices:{user_id}", device_id))


def is_known_ip(user_id: str, ip_address: Optional[str], r: any = None) -> bool:
    if not ip_address:
        return False
    r = r or _client()
    return bool(r.sismember(f"ips:{user_id}", ip_address))


def is_known_channel(user_id: str, channel: Optional[str], r: any = None) -> bool:
    if not channel:
        return False
    r = r or _client()
    return bool(r.sismember(f"channels:{user_id}", channel))


def is_known_location(user_id: str, location_bucket: Optional[str], r: any = None) -> bool:
    if not location_bucket:
        return False
    r = r or _client()
    return bool(r.sismember(f"locations:{user_id}", location_bucket))


def get_device_user_count(device_id: Optional[str], r: any = None) -> int:
    """Returns how many distinct users have transacted from this device."""
    if not device_id:
        return 0
    r = r or _client()
    return r.scard(f"device_users:{device_id}")


# ---------------------------------------------------------------------------
# Profile Update (Writes to Redis)
# ---------------------------------------------------------------------------
def update_profile(txn: dict, r: any = None):
    """Updates the user's rolling profile and device associations in Redis."""
    r = r or _client()
    user_id = txn["userId"]
    txn_id = txn.get("transactionId", str(time.time()))
    amount = float(txn.get("amount", 0.0))
    now = float(txn.get("_epoch_ts", time.time()))

    amounts_key = f"amounts:{user_id}"
    velocity_key = f"velocity:{user_id}"
    vel_amounts_key = f"velocity_amounts:{user_id}"
    profile_key = f"profile:{user_id}"
    dests_key = f"dests:{user_id}"
    devices_key = f"devices:{user_id}"
    ips_key = f"ips:{user_id}"
    channels_key = f"channels:{user_id}"
    locations_key = f"locations:{user_id}"

    existing = r.hgetall(profile_key)
    total_txn_count = int(existing.get("total_txn_count", 0)) + 1
    first_seen = existing.get("first_seen_ts", str(now))
    type_name = txn.get("type", "UNKNOWN")
    type_key = f"type_count_{type_name}"
    prev_type_count = int(existing.get(type_key, 0))

    lat = txn.get("geoLat")
    lon = txn.get("geoLon")
    loc_bucket = bucket_location(lat, lon)
    device_id = txn.get("deviceId")
    ip_addr = txn.get("ipAddress")
    channel = txn.get("channel")
    name_dest = txn.get("nameDest")

    pipe = r.pipeline()

    # 1. Rolling amounts list
    pipe.lpush(amounts_key, amount)
    pipe.ltrim(amounts_key, 0, WINDOW_SIZE - 1)

    # 2. Velocity sorted sets
    pipe.zadd(velocity_key, {txn_id: now})
    pipe.zremrangebyscore(velocity_key, 0, now - VELOCITY_RETENTION_SECONDS)
    pipe.expire(velocity_key, VELOCITY_RETENTION_SECONDS)

    # Velocity amounts sorted set: member is f"{txn_id}:{amount}"
    vel_member = f"{txn_id}:{amount}"
    pipe.zadd(vel_amounts_key, {vel_member: now})
    pipe.zremrangebyscore(vel_amounts_key, 0, now - VELOCITY_RETENTION_SECONDS)
    pipe.expire(vel_amounts_key, VELOCITY_RETENTION_SECONDS)

    # 3. Profile hash
    hash_updates = {
        "total_txn_count": total_txn_count,
        "last_txn_ts": now,
        "first_seen_ts": first_seen,
        type_key: prev_type_count + 1,
    }
    if lat is not None and lon is not None:
        hash_updates["last_geo_lat"] = float(lat)
        hash_updates["last_geo_lon"] = float(lon)
        hash_updates["last_geo_ts"] = now

    pipe.hset(profile_key, mapping=hash_updates)

    # 4. History and identity sets
    if name_dest:
        pipe.sadd(dests_key, name_dest)
    if device_id:
        pipe.sadd(devices_key, device_id)
        pipe.sadd(f"device_users:{device_id}", user_id)
    if ip_addr:
        pipe.sadd(ips_key, ip_addr)
    if channel:
        pipe.sadd(channels_key, channel)
    if loc_bucket:
        pipe.sadd(locations_key, loc_bucket)

    pipe.execute()


# ---------------------------------------------------------------------------
# Profile Inspection (Read-Only State BEFORE current transaction)
# ---------------------------------------------------------------------------
def get_profile(
    user_id: str,
    check_amount: Optional[float] = None,
    current_lat: Optional[float] = None,
    current_lon: Optional[float] = None,
    current_ts: Optional[float] = None,
    r: any = None,
) -> dict:
    """Reads the current profile for a user prior to processing a transaction."""
    r = r or _client()

    profile_key = f"profile:{user_id}"
    velocity_key = f"velocity:{user_id}"
    vel_amounts_key = f"velocity_amounts:{user_id}"
    amounts_key = f"amounts:{user_id}"

    raw = r.hgetall(profile_key)
    total_txn_count = int(raw.get("total_txn_count", 0))
    is_cold_start = total_txn_count < COLD_START_THRESHOLD

    now = float(current_ts if current_ts is not None else time.time())

    # Velocity counts
    txn_count_1h = r.zcount(velocity_key, now - VELOCITY_WINDOWS["1h"], now)
    txn_count_24h = r.zcount(velocity_key, now - VELOCITY_WINDOWS["24h"], now)
    txn_count_7d = r.zcount(velocity_key, now - VELOCITY_WINDOWS["7d"], now)

    # Velocity amount sums
    def _calc_amount_sum(min_ts: float) -> float:
        members = r.zrangebyscore(vel_amounts_key, min_ts, now)
        total = 0.0
        for m in members:
            try:
                parts = m.rsplit(":", 1)
                if len(parts) == 2:
                    total += float(parts[1])
            except (ValueError, IndexError):
                continue
        return round(total, 2)

    amount_sum_1h = _calc_amount_sum(now - VELOCITY_WINDOWS["1h"])
    amount_sum_24h = _calc_amount_sum(now - VELOCITY_WINDOWS["24h"])
    amount_sum_7d = _calc_amount_sum(now - VELOCITY_WINDOWS["7d"])

    # Identity / behavior sets
    devices = sorted(list(r.smembers(f"devices:{user_id}")))
    ips = sorted(list(r.smembers(f"ips:{user_id}")))
    channels = sorted(list(r.smembers(f"channels:{user_id}")))
    locations = sorted(list(r.smembers(f"locations:{user_id}")))
    unique_dest_count = r.scard(f"dests:{user_id}")

    # Timestamps & Age
    first_seen_ts = float(raw.get("first_seen_ts", now)) if raw.get("first_seen_ts") else None
    last_txn_ts = float(raw.get("last_txn_ts", now)) if raw.get("last_txn_ts") else None

    account_age_days = round((now - first_seen_ts) / 86400.0, 2) if first_seen_ts else 0.0
    time_since_last_txn_sec = (
        round(max(now - last_txn_ts, 0.0), 2) if last_txn_ts is not None else 86400.0
    )

    # Geo distance and travel velocity
    last_lat = float(raw["last_geo_lat"]) if "last_geo_lat" in raw else None
    last_lon = float(raw["last_geo_lon"]) if "last_geo_lon" in raw else None
    last_geo_ts = float(raw["last_geo_ts"]) if "last_geo_ts" in raw else last_txn_ts

    geo_distance_km = 0.0
    implied_speed_kmh = 0.0
    if (
        current_lat is not None
        and current_lon is not None
        and last_lat is not None
        and last_lon is not None
    ):
        geo_distance_km = round(
            haversine_distance(last_lat, last_lon, current_lat, current_lon), 2
        )
        time_diff_hours = (
            max(now - last_geo_ts, 1.0) / 3600.0 if last_geo_ts is not None else 1.0
        )
        implied_speed_kmh = round(geo_distance_km / time_diff_hours, 2)

    # Collect type counts from hash
    type_counts = {}
    for k, v in raw.items():
        if k.startswith("type_count_"):
            t_name = k.replace("type_count_", "")
            type_counts[t_name] = int(v)

    base = {
        "userId": user_id,
        "coldStart": is_cold_start,
        "totalTxnCount": total_txn_count,
        "firstSeenTs": first_seen_ts,
        "lastTxnTs": last_txn_ts,
        "accountAgeDays": account_age_days,
        "timeSinceLastTxnSec": time_since_last_txn_sec,
        # Velocity
        "txnCount1h": txn_count_1h,
        "txnCount24h": txn_count_24h,
        "txnCount7d": txn_count_7d,
        "amountSum1h": amount_sum_1h,
        "amountSum24h": amount_sum_24h,
        "amountSum7d": amount_sum_7d,
        # Identity / History
        "uniqueDestCount": unique_dest_count,
        "deviceIds": devices,
        "ipAddresses": ips,
        "channels": channels,
        "locations": locations,
        "typeCounts": type_counts,
        # Geolocation
        "lastGeo": {"lat": last_lat, "lon": last_lon} if last_lat is not None else None,
        "geoDistanceKm": geo_distance_km,
        "impliedTravelSpeedKmh": implied_speed_kmh,
        "isImpossibleTravel": bool(geo_distance_km > 100.0 and implied_speed_kmh > 800.0),
    }

    if is_cold_start:
        base["amountStats"] = None
        base["isAmountOutlier"] = None
        return base

    amounts = [float(a) for a in r.lrange(amounts_key, 0, -1)]
    stats = _robust_amount_stats(amounts)
    base["amountStats"] = stats

    if check_amount is not None:
        base["isAmountOutlier"] = is_amount_outlier(float(check_amount), stats)
    else:
        base["isAmountOutlier"] = None

    return base
