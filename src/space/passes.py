"""
Overhead Satellite Pass Predictor ("Spot the ISS Over My City").

Uses C++-vectorized SGP4 propagation, exact WGS-84 observer ECEF/ENU
topocentric geometry, Earth-shadow sunlight physics, and local solar twilight
angle to predict upcoming overhead passes and naked-eye sighting opportunities
for ISS, Tiangong, Hubble, or any live NORAD catalog object.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from sgp4.api import jday

from src.physics.ephemeris import seconds_since_j2000, sun_position
from src.physics.forces import _earth_shadow_factor
from src.propagation.sgp4_propagator import (
    propagate_teme_array_m,
    satrec_from_tle,
)

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)

_COMPASS_16 = (
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
)

PRESET_CITIES: List[Dict[str, Any]] = [
    {"id": "new-delhi", "name": "New Delhi, IN", "lat": 28.6139, "lon": 77.2090},
    {"id": "mumbai", "name": "Mumbai, IN", "lat": 19.0760, "lon": 72.8777},
    {"id": "bengaluru", "name": "Bengaluru, IN", "lat": 12.9716, "lon": 77.5946},
    {"id": "kolkata", "name": "Kolkata, IN", "lat": 22.5726, "lon": 88.3639},
    {"id": "new-york", "name": "New York, US", "lat": 40.7128, "lon": -74.0060},
    {"id": "london", "name": "London, UK", "lat": 51.5074, "lon": -0.1278},
    {"id": "tokyo", "name": "Tokyo, JP", "lat": 35.6762, "lon": 139.6503},
    {"id": "sydney", "name": "Sydney, AU", "lat": -33.8688, "lon": 151.2093},
]


def _azimuth_to_compass(az_deg: float) -> str:
    idx = int(round((az_deg % 360.0) / 22.5)) % 16
    return _COMPASS_16[idx]


def _geodetic_to_ecef(lat_deg: float, lon_deg: float, elev_m: float = 0.0) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (N + elev_m) * cos_lat * math.cos(lon)
    y = (N + elev_m) * cos_lat * math.sin(lon)
    z = (N * (1.0 - _WGS84_E2) + elev_m) * sin_lat
    return np.array([x, y, z], dtype=float)


def _enu_rotation_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Return 3x3 matrix mapping ECEF delta vectors to local East-North-Up (ENU)."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    s_lat, c_lat = math.sin(lat), math.cos(lat)
    s_lon, c_lon = math.sin(lon), math.cos(lon)
    return np.array(
        [
            [-s_lon, c_lon, 0.0],
            [-s_lat * c_lon, -s_lat * s_lon, c_lat],
            [c_lat * c_lon, c_lat * s_lon, s_lat],
        ],
        dtype=float,
    )


def _gmst_radians_array(t0_utc: datetime, offsets_s: np.ndarray) -> np.ndarray:
    jd0, fr0 = jday(
        t0_utc.year, t0_utc.month, t0_utc.day,
        t0_utc.hour, t0_utc.minute,
        t0_utc.second + t0_utc.microsecond * 1e-6,
    )
    jd_ut1 = (jd0 + fr0) + offsets_s / 86400.0
    T = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * (T ** 2)
        - 6.2e-6 * (T ** 3)
    )
    return (((gmst_sec % 86400.0) / 240.0) * (np.pi / 180.0)) % (2.0 * np.pi)


def predict_passes_from_tle(
    tle1: str,
    tle2: str,
    lat_deg: float,
    lon_deg: float,
    elev_m: float = 0.0,
    hours: float = 48.0,
    min_elevation_deg: float = 10.0,
    step_s: float = 20.0,
    start_utc: Optional[datetime] = None,
    max_passes: int = 12,
) -> List[Dict[str, Any]]:
    """
    Compute upcoming overhead passes for a satellite TLE over an observer at
    (lat_deg, lon_deg, elev_m) with real twilight + sunlight visibility analysis.
    """
    if not (-90.0 <= lat_deg <= 90.0) or not (-180.0 <= lon_deg <= 180.0):
        raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180]")

    t0 = start_utc or datetime.now(timezone.utc)
    if t0.tzinfo is None:
        t0 = t0.replace(tzinfo=timezone.utc)
    else:
        t0 = t0.astimezone(timezone.utc)

    hours = max(1.0, min(96.0, float(hours)))
    step_s = max(5.0, min(60.0, float(step_s)))
    min_el = max(0.0, min(85.0, float(min_elevation_deg)))

    sat = satrec_from_tle(tle1, tle2)
    total_s = hours * 3600.0
    offsets = np.arange(0.0, total_s + step_s * 0.5, step_s, dtype=float)

    r_teme, _, errs = propagate_teme_array_m(sat, t0, offsets)
    valid_mask = errs == 0
    if not np.any(valid_mask):
        return []

    # Rotate TEME -> ECEF vectorized via GMST
    gmst = _gmst_radians_array(t0, offsets)
    c_g = np.cos(gmst)
    s_g = np.sin(gmst)

    x_ecef = c_g * r_teme[:, 0] + s_g * r_teme[:, 1]
    y_ecef = -s_g * r_teme[:, 0] + c_g * r_teme[:, 1]
    z_ecef = r_teme[:, 2]
    r_ecef = np.column_stack((x_ecef, y_ecef, z_ecef))

    obs_ecef = _geodetic_to_ecef(lat_deg, lon_deg, elev_m)
    R_enu = _enu_rotation_matrix(lat_deg, lon_deg)

    delta_ecef = r_ecef - obs_ecef[None, :]
    enu = delta_ecef @ R_enu.T  # shape (N, 3): East, North, Up
    rng = np.linalg.norm(enu, axis=1)
    safe_rng = np.maximum(rng, 1.0)
    el_deg = np.degrees(np.arcsin(np.clip(enu[:, 2] / safe_rng, -1.0, 1.0)))
    az_deg = (np.degrees(np.arctan2(enu[:, 0], enu[:, 1])) + 360.0) % 360.0

    # Segment contiguous windows above horizon (el >= 0) that peak >= min_el
    above = valid_mask & (el_deg >= 0.0)
    passes: List[Dict[str, Any]] = []
    n = len(offsets)
    i = 0

    while i < n and len(passes) < max_passes:
        if not above[i]:
            i += 1
            continue
        start_i = i
        while i < n and above[i]:
            i += 1
        end_i = i - 1

        seg_el = el_deg[start_i : end_i + 1]
        peak_rel = int(np.argmax(seg_el))
        peak_i = start_i + peak_rel
        max_el_val = float(el_deg[peak_i])

        if max_el_val < min_el:
            continue

        t_rise = t0 + timedelta(seconds=float(offsets[start_i]))
        t_peak = t0 + timedelta(seconds=float(offsets[peak_i]))
        t_set = t0 + timedelta(seconds=float(offsets[end_i]))
        dur_s = max(step_s, float(offsets[end_i] - offsets[start_i]))

        # Real Sun elevation at observer + Earth-shadow check on satellite at peak
        t_j2000_peak = seconds_since_j2000(t_peak)
        r_sun_eci = sun_position(t_j2000_peak)
        g_peak = float(gmst[peak_i])
        cg_p, sg_p = math.cos(g_peak), math.sin(g_peak)
        r_sun_ecef = np.array(
            [
                cg_p * r_sun_eci[0] + sg_p * r_sun_eci[1],
                -sg_p * r_sun_eci[0] + cg_p * r_sun_eci[1],
                r_sun_eci[2],
            ],
            dtype=float,
        )
        sun_enu = R_enu @ (r_sun_ecef - obs_ecef)
        sun_el_deg = float(
            math.degrees(math.asin(max(-1.0, min(1.0, sun_enu[2] / max(float(np.linalg.norm(sun_enu)), 1.0)))))
        )
        sat_sunlit = _earth_shadow_factor(r_teme[peak_i], r_sun_eci) > 0.5

        if sun_el_deg <= -6.0 and sat_sunlit:
            visibility = "VISIBLE"
        elif sun_el_deg > -6.0:
            visibility = "DAYLIGHT"
        else:
            visibility = "ECLIPSED"

        # Sample up to 15 polar (az, el) points for clean sky-dome plotting
        seg_len = end_i - start_i + 1
        arc_indices = np.linspace(start_i, end_i, min(15, seg_len), dtype=int)
        sky_arc = [
            {
                "az_deg": round(float(az_deg[k]), 1),
                "el_deg": round(max(0.0, float(el_deg[k])), 1),
            }
            for k in arc_indices
        ]

        rise_az = float(az_deg[start_i])
        peak_az = float(az_deg[peak_i])
        set_az = float(az_deg[end_i])

        passes.append(
            {
                "rise_utc": t_rise.isoformat(),
                "peak_utc": t_peak.isoformat(),
                "set_utc": t_set.isoformat(),
                "starts_in_s": int(round((t_rise - t0).total_seconds())),
                "duration_s": int(round(dur_s)),
                "max_elevation_deg": round(max_el_val, 1),
                "peak_slant_range_km": round(float(rng[peak_i]) / 1000.0, 1),
                "rise_azimuth_deg": round(rise_az, 1),
                "rise_compass": _azimuth_to_compass(rise_az),
                "peak_azimuth_deg": round(peak_az, 1),
                "peak_compass": _azimuth_to_compass(peak_az),
                "set_azimuth_deg": round(set_az, 1),
                "set_compass": _azimuth_to_compass(set_az),
                "sun_elevation_deg": round(sun_el_deg, 1),
                "sat_sunlit": bool(sat_sunlit),
                "is_visible": visibility == "VISIBLE",
                "visibility": visibility,
                "sky_arc": sky_arc,
            }
        )

    return passes


def predict_live_passes(
    lat_deg: float,
    lon_deg: float,
    norad_id: int = 25544,
    hours: float = 48.0,
    min_elevation_deg: float = 10.0,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Fetch fresh live TLE for `norad_id` from CelesTrak and compute upcoming
    overhead passes over (lat_deg, lon_deg).
    """
    from src.data.live_catalog import fetch_live_target_tle

    rec = fetch_live_target_tle(
        norad_id=int(norad_id),
        force_refresh=force_refresh,
        allow_stale_fallback=True,
    )
    now = datetime.now(timezone.utc)
    passes = predict_passes_from_tle(
        tle1=rec["tle1"],
        tle2=rec["tle2"],
        lat_deg=float(lat_deg),
        lon_deg=float(lon_deg),
        hours=float(hours),
        min_elevation_deg=float(min_elevation_deg),
        start_utc=now,
    )
    visible_count = sum(1 for p in passes if p["is_visible"])

    return {
        "generated_at_utc": now.isoformat(),
        "satellite": {
            "name": rec["name"],
            "norad_id": rec["norad_id"],
            "freshness": rec.get("freshness"),
            "tle_age_hours": rec.get("tle_age_hours"),
        },
        "observer": {
            "latitude_deg": round(float(lat_deg), 4),
            "longitude_deg": round(float(lon_deg), 4),
        },
        "window_hours": float(hours),
        "min_elevation_deg": float(min_elevation_deg),
        "total_passes": len(passes),
        "visible_passes": visible_count,
        "passes": passes,
        "preset_cities": PRESET_CITIES,
    }
