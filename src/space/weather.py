"""
Live Space Weather Intelligence (NOAA SWPC) + Thermospheric Drag Tie-In.

Fetches real-time solar & geomagnetic telemetry from NOAA's public SWPC JSON feeds
(no API key required):
  - Planetary Kp-index (geomagnetic storm intensity)
  - 10.7 cm Solar Radio Flux (F10.7 sfu — primary driver of EUV thermospheric heating)
  - Solar wind speed (km/s) & NOAA R/S/G storm scales

Computes an empirical thermospheric density multiplier (`drag_density_scale`) that
feeds directly into Engine-2's AtmosphericDrag model so geomagnetic storms and high
solar activity physically affect LEO conjunction propagation.
"""
from __future__ import annotations

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

SWPC_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
SWPC_F107_URL = "https://services.swpc.noaa.gov/products/summary/10cm-flux.json"
SWPC_WIND_SPEED_URL = "https://services.swpc.noaa.gov/products/summary/solar-wind-speed.json"
SWPC_SCALES_URL = "https://services.swpc.noaa.gov/products/noaa-scales.json"

_HEADERS = {
    "User-Agent": "SpaceDebrisLab/1.0 (Space Weather Module)",
    "Accept": "application/json",
}

_CACHE_TTL_S = 900.0  # 15 minutes
_WEATHER_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def kp_to_noaa_g_scale(kp: float) -> Tuple[str, str]:
    """Map planetary Kp-index [0..9] to official NOAA G-scale (G0-G5)."""
    k = float(kp)
    if k >= 9.0:
        return "G5", "Extreme Geomagnetic Storm"
    if k >= 8.0:
        return "G4", "Severe Geomagnetic Storm"
    if k >= 7.0:
        return "G3", "Strong Geomagnetic Storm"
    if k >= 6.0:
        return "G2", "Moderate Geomagnetic Storm"
    if k >= 5.0:
        return "G1", "Minor Geomagnetic Storm"
    if k >= 4.0:
        return "G0", "Active Geomagnetic Field"
    return "G0", "Quiet Geomagnetic Field"


def thermospheric_drag_multiplier(
    f107_sfu: float = 120.0,
    kp_index: float = 2.0,
) -> Dict[str, Any]:
    """
    Empirical thermospheric density multiplier relative to quiet-Sun baseline
    (F10.7 = 120 sfu, Kp = 2.0 -> 1.0x), inspired by Jacchia/NRLMSISE LEO scaling
    at ~400 km altitude.

    - Elevated solar EUV (F10.7) raises exospheric temperature and expands the
      upper atmosphere.
    - Geomagnetic storms (Kp >= 4) deposit Joule heating into the thermosphere,
      causing rapid multi-fold density spikes in LEO (e.g. Starlink Feb 2022 storm).
    """
    f107 = max(65.0, min(350.0, float(f107_sfu)))
    kp = max(0.0, min(9.0, float(kp_index)))

    # Solar EUV baseline factor: ~0.55x at solar min (F10.7=70), 1.0x at 120, ~2.2x at 250
    f107_factor = math.exp(0.0062 * (f107 - 120.0))

    # Geomagnetic Joule heating factor: ~1.0x for Kp<=2, ramps smoothly to ~2.8x at Kp=8-9
    kp_excess = max(0.0, kp - 2.0)
    kp_factor = 1.0 + 0.08 * kp_excess + 0.025 * (kp_excess ** 2)

    scale = round(max(0.4, min(5.0, f107_factor * kp_factor)), 3)

    if scale >= 2.2:
        impact = "SEVERE_DRAG_ELEVATION"
        advisory = "Severe thermospheric expansion; accelerated LEO orbital decay and heightened TLE along-track growth."
    elif scale >= 1.5:
        impact = "ELEVATED_DRAG"
        advisory = "Elevated upper-atmosphere density; increased LEO drag and faster conjunction uncertainty growth."
    elif scale <= 0.75:
        impact = "LOW_SOLAR_DRAG"
        advisory = "Quiet solar-minimum thermosphere; reduced LEO drag relative to nominal baseline."
    else:
        impact = "NOMINAL"
        advisory = "Nominal thermospheric drag conditions for LEO operations."

    return {
        "drag_density_scale": scale,
        "f107_factor": round(f107_factor, 3),
        "kp_factor": round(kp_factor, 3),
        "impact_level": impact,
        "advisory": advisory,
    }


def _get_json(url: str, timeout: float = 8.0) -> Any:
    resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _parse_kp_series(raw: Any) -> Tuple[Optional[float], Optional[str], List[Dict[str, Any]]]:
    """
    Parse NOAA SWPC planetary K-index table:
      [["time_tag","Kp","a_running","station_count"], ["2026-...", "3.33", ...], ...]
    """
    if not isinstance(raw, list) or len(raw) < 2:
        return None, None, []

    history: List[Dict[str, Any]] = []
    for row in raw[1:]:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        try:
            time_tag = str(row[0])
            kp_val = float(row[1])
            history.append({"time_utc": time_tag, "kp": round(kp_val, 2)})
        except Exception:
            continue

    if not history:
        return None, None, []

    latest = history[-1]
    return latest["kp"], latest["time_utc"], history[-24:]


def _parse_f107(raw: Any) -> Tuple[Optional[float], Optional[str]]:
    if isinstance(raw, dict):
        val = raw.get("Flux") or raw.get("flux")
        ts = raw.get("TimeStamp") or raw.get("time_tag")
        if val is not None:
            return float(val), (str(ts) if ts else None)
    return None, None


def _parse_wind_speed(raw: Any) -> Tuple[Optional[float], Optional[str]]:
    if isinstance(raw, dict):
        val = raw.get("WindSpeed") or raw.get("wind_speed")
        ts = raw.get("TimeStamp") or raw.get("time_tag")
        if val is not None:
            return float(val), (str(ts) if ts else None)
    return None, None


def _parse_noaa_scales(raw: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(raw, dict):
        cur = raw.get("0") or {}
        if isinstance(cur, dict):
            for key in ("R", "S", "G"):
                blk = cur.get(key)
                if isinstance(blk, dict):
                    out[key] = {
                        "scale": f"{key}{blk.get('Scale', '0')}",
                        "text": str(blk.get("Text", "none")),
                    }
    return out


def fetch_space_weather(force_refresh: bool = False, timeout: float = 8.0) -> Dict[str, Any]:
    """
    Fetch live space weather from NOAA SWPC with 15-minute in-memory TTL cache
    and honest quiet-baseline fallback if offline.
    """
    now_mono = time.monotonic()
    if (
        not force_refresh
        and _WEATHER_CACHE["data"] is not None
        and (now_mono - _WEATHER_CACHE["ts"]) < _CACHE_TTL_S
    ):
        cached = dict(_WEATHER_CACHE["data"])
        cached["freshness"] = "live_cache"
        return cached

    fetched_at = datetime.now(timezone.utc).isoformat()
    results: Dict[str, Any] = {}
    errors: List[str] = []

    urls = {
        "kp": SWPC_KP_URL,
        "f107": SWPC_F107_URL,
        "wind": SWPC_WIND_SPEED_URL,
        "scales": SWPC_SCALES_URL,
    }

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_get_json, url, timeout): name for name, url in urls.items()}
        for fut, name in futs.items():
            try:
                results[name] = fut.result()
            except Exception as exc:
                errors.append(f"{name}: {exc}")

    kp_val, kp_time, kp_history = _parse_kp_series(results.get("kp"))
    f107_val, f107_time = _parse_f107(results.get("f107"))
    wind_val, wind_time = _parse_wind_speed(results.get("wind"))
    noaa_scales = _parse_noaa_scales(results.get("scales"))

    any_live = any(x is not None for x in (kp_val, f107_val, wind_val))

    eff_kp = kp_val if kp_val is not None else 2.0
    eff_f107 = f107_val if f107_val is not None else 120.0
    g_code, g_label = kp_to_noaa_g_scale(eff_kp)
    drag = thermospheric_drag_multiplier(f107_sfu=eff_f107, kp_index=eff_kp)

    payload: Dict[str, Any] = {
        "fetched_at_utc": fetched_at,
        "source": "NOAA Space Weather Prediction Center (SWPC)",
        "freshness": "live_network" if any_live else "fallback_quiet_baseline",
        "kp_index": round(eff_kp, 2),
        "kp_observed_utc": kp_time,
        "kp_history_24": kp_history,
        "geomagnetic_scale": g_code,
        "geomagnetic_status": g_label,
        "solar_flux_f107_sfu": round(eff_f107, 1),
        "f107_observed_utc": f107_time,
        "solar_wind_kms": round(wind_val, 1) if wind_val is not None else None,
        "solar_wind_observed_utc": wind_time,
        "noaa_scales": noaa_scales or {
            "G": {"scale": g_code, "text": g_label},
        },
        "leo_drag_model": drag,
        "warnings": errors,
    }

    if any_live:
        _WEATHER_CACHE["ts"] = now_mono
        _WEATHER_CACHE["data"] = payload

    return payload


def clear_weather_cache() -> None:
    _WEATHER_CACHE["ts"] = 0.0
    _WEATHER_CACHE["data"] = None
