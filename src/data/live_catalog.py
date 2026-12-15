"""
Automatic Live Orbital Catalog Fetcher (CelesTrak GP Bulk API).

Fetches fresh real-time TLE catalogs directly from CelesTrak without relying on
static local NORAD ID lists, extracts orbital shell bounds, and applies a
Hoots perigee/apogee altitude sieve to select physically intersecting debris
around a chosen target spacecraft.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from src.propagation.sgp4_propagator import (
    orbital_shell_from_satrec,
    satrec_from_tle,
    tle_epoch_utc,
)

logger = logging.getLogger(__name__)

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
LIVE_CATALOG_CACHE_FILE = Path(os.getenv("LIVE_CATALOG_CACHE_FILE", "live_catalog_cache.json"))
LIVE_CATALOG_TTL = timedelta(minutes=float(os.getenv("LIVE_CATALOG_TTL_MINUTES", "30")))

# Curated live CelesTrak GP groups for automated space-debris & LEO conjunction scanning
LIVE_DEBRIS_GROUPS: Dict[str, Dict[str, str]] = {
    "cosmos-1408-debris": {
        "label": "Cosmos 1408 ASAT Debris",
        "description": "Fragments from the Nov 2021 Cosmos 1408 anti-satellite test (LEO ~400-600 km).",
        "category": "debris",
    },
    "cosmos-2251-debris": {
        "label": "Cosmos 2251 Collision Debris",
        "description": "Fragments from the 2009 Iridium 33 / Cosmos 2251 hypervelocity collision.",
        "category": "debris",
    },
    "iridium-33-debris": {
        "label": "Iridium 33 Collision Debris",
        "description": "Fragments from the 2009 Iridium 33 collision cloud.",
        "category": "debris",
    },
    "1999-025": {
        "label": "Fengyun-1C ASAT Debris",
        "description": "Long-lived fragments from the 2007 Fengyun-1C test.",
        "category": "debris",
    },
    "stations": {
        "label": "Space Stations",
        "description": "Crewed stations and visiting vehicles (ISS, Tiangong/CSS, etc.).",
        "category": "stations",
    },
    "last-30-days": {
        "label": "Last 30 Days Launches",
        "description": "Freshly launched payloads and rocket bodies from the past 30 days.",
        "category": "recent",
    },
    "active": {
        "label": "Active Satellites",
        "description": "Operational spacecraft across LEO, MEO, and GEO.",
        "category": "active",
    },
}

DEFAULT_SCAN_GROUPS: Tuple[str, ...] = (
    "cosmos-1408-debris",
    "cosmos-2251-debris",
    "iridium-33-debris",
    "1999-025",
    "stations",
)

FEATURED_TARGETS: List[Dict[str, Any]] = [
    {"norad_id": 25544, "name": "ISS (ZARYA)", "category": "Space Station", "nominal_alt_km": 420},
    {"norad_id": 48274, "name": "CSS (TIANHE / TIANGONG)", "category": "Space Station", "nominal_alt_km": 390},
    {"norad_id": 20580, "name": "HST (HUBBLE)", "category": "Space Telescope", "nominal_alt_km": 525},
    {"norad_id": 43013, "name": "NOAA 20 (JPSS-1)", "category": "Earth Observation", "nominal_alt_km": 830},
    {"norad_id": 39084, "name": "LANDSAT 8", "category": "Earth Observation", "nominal_alt_km": 705},
]

_HTTP_HEADERS = {
    "User-Agent": "SpaceDebrisLab/1.0 (+https://celestrak.org)",
    "Accept": "text/plain, */*;q=0.8",
}


def _looks_like_html_or_error(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    if t.startswith("<!doctype") or t.startswith("<html") or "<html" in t[:400]:
        return True
    if "no gp data found" in t[:300] or "invalid query" in t[:300]:
        return True
    return False


def _extract_norad_from_tle1(line1: str) -> Optional[int]:
    try:
        return int(line1[2:7].strip())
    except Exception:
        return None


def parse_tle_catalog(
    text: str,
    source_group: str = "celestrak",
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """
    Parse a multi-object 2-line or 3-line TLE text response into structured records
    enriched with SGP4 orbital shell parameters (perigee/apogee/inclination/epoch age).
    """
    now = now_utc or datetime.now(timezone.utc)
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

    records: List[Dict[str, Any]] = []
    seen_ids: set[int] = set()
    i = 0
    n = len(lines)

    while i < n:
        name: Optional[str] = None
        l1: Optional[str] = None
        l2: Optional[str] = None

        if i + 2 < n and (not lines[i].startswith("1 ")) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name = lines[i]
            l1 = lines[i + 1]
            l2 = lines[i + 2]
            i += 3
        elif i + 1 < n and lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            l1 = lines[i]
            l2 = lines[i + 1]
            i += 2
        else:
            i += 1
            continue

        norad_id = _extract_norad_from_tle1(l1)
        if norad_id is None or norad_id in seen_ids:
            continue

        try:
            sat = satrec_from_tle(l1, l2)
            shell = orbital_shell_from_satrec(sat)
            ep = tle_epoch_utc(sat)
            age_hours = max(0.0, (now - ep).total_seconds() / 3600.0)
        except Exception:
            continue

        seen_ids.add(norad_id)
        intl_desig = l1[9:17].strip() if len(l1) >= 17 else ""
        records.append(
            {
                "norad_id": norad_id,
                "name": (name or f"NORAD-{norad_id}").strip(),
                "intl_designator": intl_desig,
                "tle1": l1,
                "tle2": l2,
                "source_group": source_group,
                "tle_epoch_utc": ep.isoformat(),
                "tle_age_hours": round(age_hours, 2),
                **shell,
            }
        )

    return records


def _load_live_cache() -> Dict[str, Any]:
    if not LIVE_CATALOG_CACHE_FILE.exists():
        return {}
    try:
        data = json.loads(LIVE_CATALOG_CACHE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_live_cache(cache: Dict[str, Any]) -> None:
    try:
        LIVE_CATALOG_CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to save live catalog cache: %s", exc)


def _fetch_celestrak_raw(params: Dict[str, str], timeout: float = 15.0) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, 3):
        try:
            resp = requests.get(
                CELESTRAK_GP_URL,
                params=params,
                headers=_HTTP_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            text = resp.text or ""
            if _looks_like_html_or_error(text):
                raise RuntimeError(f"CelesTrak returned non-TLE content for {params}")
            return text
        except Exception as exc:
            last_exc = exc
            time.sleep(0.4 * attempt)
    raise RuntimeError(f"CelesTrak fetch failed for {params}: {last_exc}") from last_exc


def fetch_live_target_tle(
    norad_id: int,
    force_refresh: bool = True,
    allow_stale_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Fetch a fresh live TLE record for a single target NORAD ID directly from CelesTrak.
    """
    norad_id = int(norad_id)
    now = datetime.now(timezone.utc)
    cache_key = f"target:{norad_id}"
    cache = _load_live_cache()

    if not force_refresh and cache_key in cache:
        entry = cache[cache_key]
        try:
            ts = datetime.fromisoformat(entry["fetched_at_utc"])
            if now - ts < LIVE_CATALOG_TTL and entry.get("record"):
                rec = dict(entry["record"])
                rec["freshness"] = "live_cache"
                rec["fetched_at_utc"] = entry["fetched_at_utc"]
                return rec
        except Exception:
            pass

    try:
        raw = _fetch_celestrak_raw({"CATNR": str(norad_id), "FORMAT": "TLE"})
        parsed = parse_tle_catalog(raw, source_group=f"catnr:{norad_id}", now_utc=now)
        if not parsed:
            raise RuntimeError(f"No valid TLE parsed for NORAD {norad_id}")
        rec = parsed[0]
        rec["freshness"] = "live_network"
        rec["fetched_at_utc"] = now.isoformat()
        cache[cache_key] = {"fetched_at_utc": now.isoformat(), "record": rec}
        _save_live_cache(cache)
        return rec
    except Exception as exc:
        if allow_stale_fallback and cache_key in cache and cache[cache_key].get("record"):
            rec = dict(cache[cache_key]["record"])
            rec["freshness"] = "stale_cache_fallback"
            rec["fetched_at_utc"] = cache[cache_key].get("fetched_at_utc")
            rec["fetch_warning"] = str(exc)
            return rec
        raise


def fetch_live_group(
    group: str,
    force_refresh: bool = True,
    allow_stale_fallback: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Fetch all fresh TLEs in a CelesTrak GP group in a single HTTP request.
    Returns (records, group_meta).
    """
    group = str(group).strip().lower()
    if group not in LIVE_DEBRIS_GROUPS:
        raise ValueError(f"Unsupported live catalog group: {group!r}. Allowed: {sorted(LIVE_DEBRIS_GROUPS)}")

    now = datetime.now(timezone.utc)
    cache_key = f"group:{group}"
    cache = _load_live_cache()

    if not force_refresh and cache_key in cache:
        entry = cache[cache_key]
        try:
            ts = datetime.fromisoformat(entry["fetched_at_utc"])
            if now - ts < LIVE_CATALOG_TTL and isinstance(entry.get("records"), list):
                return entry["records"], {
                    "group": group,
                    "count": len(entry["records"]),
                    "freshness": "live_cache",
                    "fetched_at_utc": entry["fetched_at_utc"],
                }
        except Exception:
            pass

    try:
        raw = _fetch_celestrak_raw({"GROUP": group, "FORMAT": "TLE"})
        records = parse_tle_catalog(raw, source_group=group, now_utc=now)
        cache[cache_key] = {
            "fetched_at_utc": now.isoformat(),
            "records": records,
        }
        _save_live_cache(cache)
        return records, {
            "group": group,
            "count": len(records),
            "freshness": "live_network",
            "fetched_at_utc": now.isoformat(),
        }
    except Exception as exc:
        if allow_stale_fallback and cache_key in cache and isinstance(cache[cache_key].get("records"), list):
            recs = cache[cache_key]["records"]
            return recs, {
                "group": group,
                "count": len(recs),
                "freshness": "stale_cache_fallback",
                "fetched_at_utc": cache[cache_key].get("fetched_at_utc"),
                "warning": str(exc),
            }
        raise


def filter_by_orbital_shell(
    target_record: Dict[str, Any],
    catalog_records: Sequence[Dict[str, Any]],
    altitude_buffer_km: float = 150.0,
    max_debris: int = 120,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Hoots Perigee/Apogee Orbital Shell Filter.

    Eliminates debris objects whose orbital altitude shell [perigee, apogee] cannot
    physically approach the target spacecraft's shell [target_perigee, target_apogee]
    within `altitude_buffer_km`. Automatically widens the shell buffer if fewer than
    15 objects fall inside the tight band so a live scan always returns meaningful
    nearby traffic.
    """
    target_id = int(target_record["norad_id"])
    t_per = float(target_record.get("perigee_alt_km", 400.0))
    t_apo = float(target_record.get("apogee_alt_km", 420.0))
    t_mid = 0.5 * (t_per + t_apo)

    deduped: Dict[int, Dict[str, Any]] = {}
    for rec in catalog_records:
        nid = int(rec["norad_id"])
        if nid == target_id:
            continue
        if nid not in deduped:
            deduped[nid] = rec

    all_unique = list(deduped.values())

    def _band_gap_km(rec: Dict[str, Any]) -> float:
        d_per = float(rec.get("perigee_alt_km", 0.0))
        d_apo = float(rec.get("apogee_alt_km", 0.0))
        # 0 if intervals [t_per, t_apo] and [d_per, d_apo] overlap
        if d_apo < t_per:
            return t_per - d_apo
        if d_per > t_apo:
            return d_per - t_apo
        return 0.0

    scored: List[Tuple[float, float, float, Dict[str, Any]]] = []
    for rec in all_unique:
        gap = _band_gap_km(rec)
        d_mid = 0.5 * (float(rec.get("perigee_alt_km", 0.0)) + float(rec.get("apogee_alt_km", 0.0)))
        mid_diff = abs(d_mid - t_mid)
        age_h = float(rec.get("tle_age_hours", 999.0))
        scored.append((gap, mid_diff, age_h, rec))

    used_buffer = float(altitude_buffer_km)
    selected = [item for item in scored if item[0] <= used_buffer]

    # If the orbital shell is sparse, adaptively widen buffer to find closest orbital neighbors
    if len(selected) < min(15, len(scored)):
        for wider in (300.0, 600.0, 1500.0, float("inf")):
            if wider <= used_buffer:
                continue
            cand = [item for item in scored if item[0] <= wider]
            used_buffer = wider
            selected = cand
            if len(selected) >= min(15, len(scored)):
                break

    # Prioritize exact shell overlaps (gap == 0), then closest mean altitude, then freshest TLE
    selected.sort(key=lambda x: (x[0], x[1], x[2]))
    final_records = [item[3] for item in selected[: int(max_debris)]]

    filter_meta = {
        "total_unique_catalog_objects": len(all_unique),
        "shell_matched_objects": len(selected),
        "selected_for_screening": len(final_records),
        "target_shell_km": [round(t_per, 2), round(t_apo, 2)],
        "altitude_buffer_km": (None if not math.isfinite(used_buffer) else round(used_buffer, 1))
        if isinstance(used_buffer, float)
        else used_buffer,
    }
    return final_records, filter_meta


def fetch_live_scan_package(
    target_norad_id: int = 25544,
    groups: Optional[Sequence[str]] = None,
    force_refresh: bool = True,
    altitude_buffer_km: float = 150.0,
    max_debris: int = 120,
    allow_stale_fallback: bool = True,
) -> Dict[str, Any]:
    """
    One-call automatic fresh space data pipeline:
      1. Fetches fresh target TLE directly from CelesTrak.
      2. Concurrently fetches fresh live debris/spacecraft groups from CelesTrak.
      3. Runs Hoots perigee/apogee orbital-shell filtering to isolate physically relevant
         debris intersecting the target's altitude shell.
    """
    chosen_groups = list(groups) if groups else list(DEFAULT_SCAN_GROUPS)
    for g in chosen_groups:
        if g not in LIVE_DEBRIS_GROUPS:
            raise ValueError(f"Unknown live catalog group: {g!r}")

    target_rec = fetch_live_target_tle(
        norad_id=target_norad_id,
        force_refresh=force_refresh,
        allow_stale_fallback=allow_stale_fallback,
    )

    all_records: List[Dict[str, Any]] = []
    group_reports: List[Dict[str, Any]] = []
    failed_groups: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=min(5, max(1, len(chosen_groups)))) as pool:
        futs = {
            pool.submit(
                fetch_live_group,
                g,
                force_refresh=force_refresh,
                allow_stale_fallback=allow_stale_fallback,
            ): g
            for g in chosen_groups
        }
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                recs, meta = fut.result()
                all_records.extend(recs)
                group_reports.append(meta)
            except Exception as exc:
                failed_groups.append({"group": g, "error": str(exc)})

    if not all_records:
        raise RuntimeError(
            f"Unable to fetch live orbital catalog from CelesTrak (failed groups: {failed_groups})"
        )

    selected_debris, filter_meta = filter_by_orbital_shell(
        target_record=target_rec,
        catalog_records=all_records,
        altitude_buffer_km=altitude_buffer_km,
        max_debris=max_debris,
    )

    freshness_states = {r.get("freshness") for r in group_reports} | {target_rec.get("freshness")}
    if "stale_cache_fallback" in freshness_states:
        overall_freshness = "stale_cache_fallback"
    elif "live_network" in freshness_states:
        overall_freshness = "live_network"
    else:
        overall_freshness = "live_cache"

    return {
        "target": target_rec,
        "debris": selected_debris,
        "live_meta": {
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "freshness": overall_freshness,
            "force_refresh": bool(force_refresh),
            "groups_requested": chosen_groups,
            "group_reports": group_reports,
            "failed_groups": failed_groups,
            "filter": filter_meta,
            "screened_norad_ids": [int(d["norad_id"]) for d in selected_debris],
        },
    }
