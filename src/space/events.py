"""
Live Space Events, Rocket Launches, Near-Earth Asteroids (NEOs), and NASA APOD.

Aggregates real-time spaceflight and astronomical event feeds with per-feed TTL
caching and concurrent fetching:
  - Upcoming Rocket Launches (The Space Devs — Launch Library 2, no key required)
  - Upcoming Space Events (EVAs, ISS dockings, milestones — Launch Library 2)
  - Near-Earth Objects / Asteroids approaching Earth (NASA NeoWs API)
  - Astronomy Picture of the Day (NASA APOD API)
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

LL2_LAUNCHES_URL = "https://ll.thespacedevs.com/2.2.0/launch/upcoming/"
LL2_EVENTS_URL = "https://ll.thespacedevs.com/2.2.0/event/upcoming/"
NASA_NEO_FEED_URL = "https://api.nasa.gov/neo/rest/v1/feed"
NASA_APOD_URL = "https://api.nasa.gov/planetary/apod"

_HEADERS = {
    "User-Agent": "SpaceDebrisLab/1.0 (Space Events Aggregator)",
    "Accept": "application/json",
}

_FEED_CACHE: Dict[str, Dict[str, Any]] = {}


def _nasa_key() -> str:
    return (os.getenv("NASA_API_KEY") or "DEMO_KEY").strip() or "DEMO_KEY"


def _cache_get(key: str, ttl_s: float) -> Optional[Any]:
    entry = _FEED_CACHE.get(key)
    if entry is None:
        return None
    if (time.monotonic() - entry["ts"]) < ttl_s:
        return entry["data"]
    return None


def _cache_set(key: str, data: Any) -> None:
    _FEED_CACHE[key] = {"ts": time.monotonic(), "data": data}


def clear_events_cache() -> None:
    _FEED_CACHE.clear()


def _parse_iso_countdown(iso_str: Optional[str], now: datetime) -> Optional[int]:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(round((dt - now).total_seconds()))
    except Exception:
        return None


def fetch_upcoming_launches(
    limit: int = 8,
    force_refresh: bool = False,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    cache_key = f"launches:{limit}"
    if not force_refresh:
        cached = _cache_get(cache_key, ttl_s=1800.0)
        if cached is not None:
            return {**cached, "freshness": "live_cache"}

    now = datetime.now(timezone.utc)
    resp = requests.get(
        LL2_LAUNCHES_URL,
        params={"limit": int(limit), "mode": "list"},
        headers=_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    raw = resp.json()

    items: List[Dict[str, Any]] = []
    for r in raw.get("results") or []:
        net = r.get("net")
        status_obj = r.get("status") or {}
        items.append(
            {
                "id": r.get("id"),
                "name": r.get("name"),
                "provider": r.get("lsp_name") or (r.get("launch_service_provider") or {}).get("name"),
                "mission_type": r.get("mission_type"),
                "orbit": r.get("orbit"),
                "pad": r.get("pad"),
                "location": r.get("location"),
                "net_utc": net,
                "countdown_s": _parse_iso_countdown(net, now),
                "status": status_obj.get("abbrev") or status_obj.get("name"),
                "status_description": status_obj.get("description"),
                "image": r.get("image"),
            }
        )

    out = {
        "source": "The Space Devs — Launch Library 2",
        "fetched_at_utc": now.isoformat(),
        "freshness": "live_network",
        "count": len(items),
        "items": items,
    }
    _cache_set(cache_key, out)
    return out


def fetch_upcoming_space_events(
    limit: int = 6,
    force_refresh: bool = False,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    cache_key = f"events:{limit}"
    if not force_refresh:
        cached = _cache_get(cache_key, ttl_s=1800.0)
        if cached is not None:
            return {**cached, "freshness": "live_cache"}

    now = datetime.now(timezone.utc)
    resp = requests.get(
        LL2_EVENTS_URL,
        params={"limit": int(limit)},
        headers=_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    raw = resp.json()

    items: List[Dict[str, Any]] = []
    for r in raw.get("results") or []:
        date_utc = r.get("date")
        ev_type = (r.get("type") or {}).get("name")
        items.append(
            {
                "id": r.get("id"),
                "name": r.get("name"),
                "type": ev_type,
                "description": (r.get("description") or "")[:360],
                "location": r.get("location"),
                "date_utc": date_utc,
                "countdown_s": _parse_iso_countdown(date_utc, now),
                "webcast_live": bool(r.get("webcast_live", False)),
                "feature_image": r.get("feature_image"),
                "news_url": r.get("news_url"),
                "video_url": r.get("video_url"),
            }
        )

    out = {
        "source": "The Space Devs — Launch Library 2 Events",
        "fetched_at_utc": now.isoformat(),
        "freshness": "live_network",
        "count": len(items),
        "items": items,
    }
    _cache_set(cache_key, out)
    return out


def fetch_near_earth_asteroids(
    days: int = 5,
    limit: int = 10,
    force_refresh: bool = False,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    days = max(1, min(7, int(days)))
    cache_key = f"neos:{days}:{limit}"
    if not force_refresh:
        cached = _cache_get(cache_key, ttl_s=3600.0)
        if cached is not None:
            return {**cached, "freshness": "live_cache"}

    now = datetime.now(timezone.utc)
    start_str = now.strftime("%Y-%m-%d")
    end_str = (now + timedelta(days=days)).strftime("%Y-%m-%d")

    resp = requests.get(
        NASA_NEO_FEED_URL,
        params={
            "start_date": start_str,
            "end_date": end_str,
            "api_key": _nasa_key(),
        },
        headers=_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    raw = resp.json()

    asteroids: List[Dict[str, Any]] = []
    neo_map = raw.get("near_earth_objects") or {}
    for date_key, entries in neo_map.items():
        for obj in entries or []:
            cad_list = obj.get("close_approach_data") or []
            cad = cad_list[0] if cad_list else {}
            miss = cad.get("miss_distance") or {}
            vel = cad.get("relative_velocity") or {}
            diam = (obj.get("estimated_diameter") or {}).get("meters") or {}
            try:
                miss_km = float(miss.get("kilometers", "inf"))
            except Exception:
                miss_km = float("inf")
            try:
                miss_lunar = float(miss.get("lunar", "inf"))
            except Exception:
                miss_lunar = float("inf")
            try:
                vel_kms = float(vel.get("kilometers_per_second", 0.0))
            except Exception:
                vel_kms = 0.0

            asteroids.append(
                {
                    "id": obj.get("id"),
                    "name": obj.get("name"),
                    "close_approach_date": cad.get("close_approach_date_full") or date_key,
                    "miss_distance_km": round(miss_km, 1) if miss_km != float("inf") else None,
                    "miss_distance_lunar": round(miss_lunar, 2) if miss_lunar != float("inf") else None,
                    "relative_velocity_kms": round(vel_kms, 2),
                    "diameter_min_m": round(float(diam.get("estimated_diameter_min", 0.0)), 1),
                    "diameter_max_m": round(float(diam.get("estimated_diameter_max", 0.0)), 1),
                    "is_potentially_hazardous": bool(obj.get("is_potentially_hazardous_asteroid", False)),
                    "nasa_jpl_url": obj.get("nasa_jpl_url"),
                }
            )

    asteroids.sort(
        key=lambda a: float(a["miss_distance_km"]) if a["miss_distance_km"] is not None else float("inf")
    )
    hazardous_count = sum(1 for a in asteroids if a["is_potentially_hazardous"])

    out = {
        "source": "NASA Near-Earth Object Web Service (NeoWs)",
        "fetched_at_utc": now.isoformat(),
        "freshness": "live_network",
        "window_days": days,
        "total_detected": len(asteroids),
        "hazardous_count": hazardous_count,
        "items": asteroids[: int(limit)],
    }
    _cache_set(cache_key, out)
    return out


def fetch_apod(
    force_refresh: bool = False,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    cache_key = "apod"
    if not force_refresh:
        cached = _cache_get(cache_key, ttl_s=3600.0)
        if cached is not None:
            return {**cached, "freshness": "live_cache"}

    now = datetime.now(timezone.utc)
    resp = requests.get(
        NASA_APOD_URL,
        params={"api_key": _nasa_key()},
        headers=_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    r = resp.json()

    out = {
        "source": "NASA Astronomy Picture of the Day (APOD)",
        "fetched_at_utc": now.isoformat(),
        "freshness": "live_network",
        "title": r.get("title"),
        "date": r.get("date"),
        "explanation": r.get("explanation"),
        "media_type": r.get("media_type"),
        "url": r.get("url"),
        "hdurl": r.get("hdurl"),
        "copyright": r.get("copyright"),
    }
    _cache_set(cache_key, out)
    return out


def fetch_all_space_events(
    force_refresh: bool = False,
    include_apod: bool = True,
) -> Dict[str, Any]:
    """
    Concurrently fetch upcoming launches, space events, near-Earth asteroids,
    and APOD with fault isolation per feed.
    """
    now = datetime.now(timezone.utc)
    tasks = {
        "launches": lambda: fetch_upcoming_launches(limit=8, force_refresh=force_refresh),
        "events": lambda: fetch_upcoming_space_events(limit=6, force_refresh=force_refresh),
        "asteroids": lambda: fetch_near_earth_asteroids(days=5, limit=10, force_refresh=force_refresh),
    }
    if include_apod:
        tasks["apod"] = lambda: fetch_apod(force_refresh=force_refresh)

    data: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = {pool.submit(fn): key for key, fn in tasks.items()}
        for fut, key in futs.items():
            try:
                data[key] = fut.result()
            except Exception as exc:
                errors[key] = str(exc)
                data[key] = None

    return {
        "fetched_at_utc": now.isoformat(),
        "launches": data.get("launches"),
        "events": data.get("events"),
        "asteroids": data.get("asteroids"),
        "apod": data.get("apod"),
        "errors": errors,
    }
