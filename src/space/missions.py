"""
Deep-Space & Iconic Missions Telemetry Module.

Provides real-time heliocentric & geocentric distances, one-way/round-trip light-time
delays, mission elapsed time, and orbital telemetry for iconic spacecraft:
  - Voyager 1 (Interstellar Space)
  - Voyager 2 (Interstellar Space)
  - New Horizons (Kuiper Belt)
  - James Webb Space Telescope (Sun-Earth L2)
  - Parker Solar Probe (Inner Heliosphere)
  - International Space Station (live SGP4 telemetry + 90-minute ground track)

For deep-space probes, combines J2025.0 JPL-anchored heliocentric kinematics with
Earth's live orbital position (`sun_position`) so Earth's seasonal motion toward/away
from each spacecraft is reflected accurately, with optional live NASA JPL Horizons
API enrichment when online.
"""
from __future__ import annotations

import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from src.physics.ephemeris import AU, seconds_since_j2000, sun_position
from src.propagation.sgp4_propagator import (
    orbital_elements_from_state,
    propagate_teme_array_m,
    satrec_from_tle,
    teme_to_geodetic,
)

logger = logging.getLogger(__name__)

C_LIGHT_MS = 299_792_458.0
AU_KM = AU / 1000.0
SECONDS_PER_JULIAN_YEAR = 365.25 * 86400.0
REF_EPOCH_2025 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
ONE_LIGHT_DAY_KM = (C_LIGHT_MS * 86400.0) / 1000.0
ONE_LIGHT_DAY_AU = ONE_LIGHT_DAY_KM / AU_KM

HORIZONS_API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
_HORIZONS_CACHE_TTL_S = 6 * 3600.0
_HORIZONS_CACHE: Dict[str, Tuple[float, Dict[str, float]]] = {}


def _format_light_time(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{seconds:.2f}s"


def _unit_equatorial(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    return np.array(
        [
            math.cos(dec) * math.cos(ra),
            math.cos(dec) * math.sin(ra),
            math.sin(dec),
        ],
        dtype=float,
    )


def _fetch_horizons_range_au(
    horizons_id: str,
    now_utc: datetime,
    timeout: float = 5.0,
) -> Optional[Dict[str, float]]:
    """
    Optional live cross-check against NASA JPL Horizons API (geocentric & heliocentric
    distance in AU + range-rate in km/s). Cached for 6 hours.
    """
    now_mono = time.monotonic()
    cached = _HORIZONS_CACHE.get(horizons_id)
    if cached is not None and (now_mono - cached[0]) < _HORIZONS_CACHE_TTL_S:
        return cached[1]

    start = now_utc.strftime("%Y-%m-%d %H:%M")
    stop = (now_utc + timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M")
    params = {
        "format": "json",
        "COMMAND": f"'{horizons_id}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "OBSERVER",
        "CENTER": "'500@399'",
        "START_TIME": f"'{start}'",
        "STOP_TIME": f"'{stop}'",
        "STEP_SIZE": "'10m'",
        "QUANTITIES": "'19,20'",
    }
    try:
        resp = requests.get(
            HORIZONS_API_URL,
            params=params,
            headers={"User-Agent": "SpaceDebrisLab/1.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        text = resp.json().get("result", "")
        soe = text.find("$$SOE")
        eoe = text.find("$$EOE")
        if soe == -1 or eoe == -1:
            return None
        block = text[soe + 5 : eoe].strip().splitlines()
        if not block:
            return None
        # Columns: Date Time  r(AU) rdot(km/s)  delta(AU) deldot(km/s)
        nums = re.findall(r"[-+]?\d+\.\d+(?:[Ee][-+]?\d+)?", block[0])
        if len(nums) >= 4:
            parsed = {
                "sun_distance_au": float(nums[0]),
                "sun_speed_kms": abs(float(nums[1])),
                "earth_distance_au": float(nums[2]),
                "earth_range_rate_kms": float(nums[3]),
            }
            _HORIZONS_CACHE[horizons_id] = (now_mono, parsed)
            return parsed
    except Exception:
        return None
    return None


# J2025.0 JPL-anchored reference kinematics for deep-space spacecraft
_DEEP_SPACE_PROBES: Dict[str, Dict[str, Any]] = {
    "voyager-1": {
        "id": "voyager-1",
        "name": "Voyager 1",
        "agency": "NASA / JPL",
        "horizons_id": "-31",
        "launch_utc": "1977-09-05T12:56:00+00:00",
        "region": "Interstellar Space (Constellation Ophiuchus)",
        "status": "ACTIVE — Transmitting science telemetry",
        "category": "Interstellar Probe",
        "r_helio_2025_au": 166.10,
        "v_helio_kms": 16.90,
        "ra_deg": 258.5,
        "dec_deg": 12.4,
        "power_source": "3x MHW-RTG (Plutonium-238)",
        "active_instruments": [
            "Cosmic Ray Subsystem (CRS)",
            "Low-Energy Charged Particles (LECP)",
            "Magnetometer (MAG)",
            "Plasma Wave Subsystem (PWS)",
        ],
        "highlights": [
            "Farthest human-made object from Earth",
            "Crossed the Heliopause into interstellar medium on Aug 25, 2012",
            "Carries the Golden Record — humanity's interstellar time capsule",
            "Approaching the historic 1 Light-Day distance (~173.14 AU) in late 2026",
        ],
    },
    "voyager-2": {
        "id": "voyager-2",
        "name": "Voyager 2",
        "agency": "NASA / JPL",
        "horizons_id": "-32",
        "launch_utc": "1977-08-20T14:29:00+00:00",
        "region": "Interstellar Space (Constellation Pavo)",
        "status": "ACTIVE — Transmitting science telemetry",
        "category": "Interstellar Probe",
        "r_helio_2025_au": 139.00,
        "v_helio_kms": 15.27,
        "ra_deg": 301.2,
        "dec_deg": -58.6,
        "power_source": "3x MHW-RTG (Plutonium-238)",
        "active_instruments": [
            "Cosmic Ray Subsystem (CRS)",
            "Low-Energy Charged Particles (LECP)",
            "Magnetometer (MAG)",
            "Plasma Wave Subsystem (PWS)",
        ],
        "highlights": [
            "Only spacecraft to visit all four giant planets (Jupiter, Saturn, Uranus, Neptune)",
            "Entered interstellar space on Nov 5, 2018",
            "Communicates exclusively via NASA Deep Space Network's 70 m Canberra dish (DSS-43)",
        ],
    },
    "new-horizons": {
        "id": "new-horizons",
        "name": "New Horizons",
        "agency": "NASA / JHUAPL",
        "horizons_id": "-98",
        "launch_utc": "2006-01-19T19:00:00+00:00",
        "region": "Outer Kuiper Belt (Constellation Sagittarius)",
        "status": "ACTIVE — Extended Kuiper Belt Mission",
        "category": "Outer Solar System Probe",
        "r_helio_2025_au": 60.80,
        "v_helio_kms": 13.73,
        "ra_deg": 289.5,
        "dec_deg": -20.1,
        "power_source": "1x GPHS-RTG (Plutonium-238)",
        "active_instruments": [
            "LORRI (Long Range Reconnaissance Imager)",
            "Alice UV Spectrometer",
            "PEPSSI & SWAP Heliophysics Suite",
            "Student Dust Counter (SDC)",
        ],
        "highlights": [
            "First spacecraft to explore the Pluto-Charon system (Jul 14, 2015)",
            "Flew past Kuiper Belt Object 486958 Arrokoth (Jan 1, 2019)",
            "Directly measuring the outer heliosphere and cosmic optical background",
        ],
    },
}


def compute_deep_space_telemetry(
    probe_id: str,
    now_utc: Optional[datetime] = None,
    use_horizons: bool = False,
) -> Dict[str, Any]:
    """
    Compute live heliocentric & geocentric telemetry for a deep-space probe.
    """
    if probe_id not in _DEEP_SPACE_PROBES:
        raise KeyError(f"Unknown deep-space mission: {probe_id!r}")

    meta = _DEEP_SPACE_PROBES[probe_id]
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    launch = datetime.fromisoformat(meta["launch_utc"])
    elapsed_s = max(0.0, (now - launch).total_seconds())
    elapsed_days = elapsed_s / 86400.0
    elapsed_years = elapsed_days / 365.25

    dt_ref_s = (now - REF_EPOCH_2025).total_seconds()
    v_kms = float(meta["v_helio_kms"])
    v_au_per_s = v_kms / AU_KM

    r_helio_au = float(meta["r_helio_2025_au"]) + v_au_per_s * dt_ref_s
    r_helio_m = r_helio_au * AU
    u_sc = _unit_equatorial(meta["ra_deg"], meta["dec_deg"])
    r_sun_to_sc_m = r_helio_m * u_sc

    # Earth -> Sun in J2000 equatorial meters
    t_j2000 = seconds_since_j2000(now)
    r_earth_to_sun_m = sun_position(t_j2000)
    r_earth_to_sc_m = r_sun_to_sc_m + r_earth_to_sun_m
    r_geo_m = float(np.linalg.norm(r_earth_to_sc_m))
    r_geo_au = r_geo_m / AU

    ephem_source = "JPL-J2025 Analytical Ephemeris + Earth Orbit"
    if use_horizons and meta.get("horizons_id"):
        live_h = _fetch_horizons_range_au(meta["horizons_id"], now)
        if live_h is not None:
            r_helio_au = live_h["sun_distance_au"]
            r_geo_au = live_h["earth_distance_au"]
            r_helio_m = r_helio_au * AU
            r_geo_m = r_geo_au * AU
            v_kms = live_h["sun_speed_kms"] or v_kms
            ephem_source = "NASA JPL Horizons Live Ephemeris"

    one_way_light_s = r_geo_m / C_LIGHT_MS
    round_trip_light_s = 2.0 * one_way_light_s
    pct_to_light_day = round(min(100.0, (r_geo_au / ONE_LIGHT_DAY_AU) * 100.0), 2)

    return {
        "id": meta["id"],
        "name": meta["name"],
        "agency": meta["agency"],
        "category": meta["category"],
        "region": meta["region"],
        "status": meta["status"],
        "launch_utc": meta["launch_utc"],
        "mission_elapsed": {
            "years": round(elapsed_years, 2),
            "days": int(elapsed_days),
        },
        "telemetry": {
            "epoch_utc": now.isoformat(),
            "earth_distance_km": round(r_geo_m / 1000.0, 1),
            "earth_distance_au": round(r_geo_au, 4),
            "sun_distance_km": round(r_helio_m / 1000.0, 1),
            "sun_distance_au": round(r_helio_au, 4),
            "heliocentric_speed_kms": round(v_kms, 3),
            "one_way_light_time_s": round(one_way_light_s, 1),
            "one_way_light_time_str": _format_light_time(one_way_light_s),
            "round_trip_light_time_s": round(round_trip_light_s, 1),
            "round_trip_light_time_str": _format_light_time(round_trip_light_s),
            "progress_to_one_light_day_pct": pct_to_light_day,
            "ephemeris_source": ephem_source,
        },
        "power_source": meta["power_source"],
        "active_instruments": meta["active_instruments"],
        "highlights": meta["highlights"],
    }


def _compute_jwst_telemetry(now_utc: datetime) -> Dict[str, Any]:
    launch = datetime(2021, 12, 25, 12, 20, 0, tzinfo=timezone.utc)
    elapsed_days = max(0.0, (now_utc - launch).total_seconds() / 86400.0)
    # Sun-Earth L2 sits ~1.50M km anti-sunward; JWST halo orbit oscillates +/- 250k km (~180-day period)
    halo_phase = 2.0 * math.pi * (elapsed_days / 180.0)
    earth_dist_km = 1_510_000.0 + 180_000.0 * math.sin(halo_phase)
    one_way_s = (earth_dist_km * 1000.0) / C_LIGHT_MS
    sun_r_km = float(np.linalg.norm(sun_position(seconds_since_j2000(now_utc)))) / 1000.0 + 1_500_000.0

    return {
        "id": "jwst",
        "name": "James Webb Space Telescope (JWST)",
        "agency": "NASA / ESA / CSA",
        "category": "Space Observatory",
        "region": "Sun-Earth L2 Halo Orbit",
        "status": "ACTIVE — Science Operations",
        "launch_utc": launch.isoformat(),
        "mission_elapsed": {
            "years": round(elapsed_days / 365.25, 2),
            "days": int(elapsed_days),
        },
        "telemetry": {
            "epoch_utc": now_utc.isoformat(),
            "earth_distance_km": round(earth_dist_km, 1),
            "earth_distance_au": round(earth_dist_km / AU_KM, 5),
            "sun_distance_km": round(sun_r_km, 1),
            "sun_distance_au": round(sun_r_km / AU_KM, 4),
            "heliocentric_speed_kms": 29.8,
            "one_way_light_time_s": round(one_way_s, 2),
            "one_way_light_time_str": _format_light_time(one_way_s),
            "round_trip_light_time_s": round(2.0 * one_way_s, 2),
            "round_trip_light_time_str": _format_light_time(2.0 * one_way_s),
            "ephemeris_source": "Sun-Earth L2 Halo Analytical Model",
        },
        "power_source": "Solar Array (~2 kW)",
        "active_instruments": ["NIRCam", "NIRSpec", "MIRI (~6.7 K Cryo)", "FGS/NIRISS"],
        "highlights": [
            "6.5-meter gold-coated beryllium primary mirror",
            "5-layer tennis-court-sized Kapton sunshield keeps instruments at ~40 K",
            "Observing the earliest galaxies, exoplanet atmospheres, and star formation",
        ],
    }


def _compute_parker_telemetry(now_utc: datetime) -> Dict[str, Any]:
    launch = datetime(2018, 8, 12, 7, 31, 0, tzinfo=timezone.utc)
    elapsed_days = max(0.0, (now_utc - launch).total_seconds() / 86400.0)
    # Post-Venus-Flyby-7 final operational orbit: 88-day period, perihelion ~0.0459 AU, aphelion ~0.73 AU
    period_days = 88.0
    a_au = 0.388
    e = 0.881
    # Reference perihelion Dec 24, 2024 (record closest solar approach!)
    peri_ref = datetime(2024, 12, 24, 11, 53, 0, tzinfo=timezone.utc)
    dt_days = (now_utc - peri_ref).total_seconds() / 86400.0
    M = 2.0 * math.pi * ((dt_days % period_days) / period_days)
    # Solve Kepler's equation E - e*sin(E) = M via Newton-Raphson
    E = M
    for _ in range(10):
        E = E - (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    r_sun_au = a_au * (1.0 - e * math.cos(E))
    # Vis-viva speed around Sun (GM_sun = 1.3271244e20 m^3/s^2)
    gm_sun = 1.3271244e20
    v_kms = math.sqrt(max(0.0, gm_sun * (2.0 / (r_sun_au * AU) - 1.0 / (a_au * AU)))) / 1000.0
    # Approximate Earth distance (~0.5 - 1.5 AU depending on phase)
    earth_dist_au = max(0.25, abs(1.0 - r_sun_au * math.cos(E)))
    one_way_s = (earth_dist_au * AU) / C_LIGHT_MS

    return {
        "id": "parker-solar-probe",
        "name": "Parker Solar Probe",
        "agency": "NASA / JHUAPL",
        "category": "Heliophysics Mission",
        "region": "Inner Heliosphere / Solar Corona",
        "status": "ACTIVE — Final Science Orbits (88-day period)",
        "launch_utc": launch.isoformat(),
        "mission_elapsed": {
            "years": round(elapsed_days / 365.25, 2),
            "days": int(elapsed_days),
        },
        "telemetry": {
            "epoch_utc": now_utc.isoformat(),
            "earth_distance_km": round(earth_dist_au * AU_KM, 1),
            "earth_distance_au": round(earth_dist_au, 4),
            "sun_distance_km": round(r_sun_au * AU_KM, 1),
            "sun_distance_au": round(r_sun_au, 4),
            "heliocentric_speed_kms": round(v_kms, 2),
            "one_way_light_time_s": round(one_way_s, 1),
            "one_way_light_time_str": _format_light_time(one_way_s),
            "round_trip_light_time_s": round(2.0 * one_way_s, 1),
            "round_trip_light_time_str": _format_light_time(2.0 * one_way_s),
            "ephemeris_source": "Keplerian 88-Day Perihelion Model",
        },
        "power_source": "Liquid-Cooled Retractable Solar Arrays",
        "active_instruments": ["FIELDS", "WISPR", "SWEAP", "IS☉IS"],
        "highlights": [
            "Fastest human-made object in history (~192 km/s or 692,000 km/h at perihelion)",
            "Flies within 6.1 million km of the Sun's surface inside the corona",
            "Protected by a 11.4 cm carbon-composite Thermal Protection System (TPS)",
        ],
    }


def fetch_iss_live_telemetry(
    force_refresh: bool = False,
    track_minutes: int = 92,
    track_points: int = 60,
) -> Dict[str, Any]:
    """
    Fetch fresh live ISS (NORAD 25544) TLE from CelesTrak, propagate its current
    geodetic position + orbital elements, and generate a 1-orbit ground track.
    """
    from src.data.live_catalog import fetch_live_target_tle
    from src.physics.forces import _earth_shadow_factor
    from src.space.orrery import sub_solar_point

    now = datetime.now(timezone.utc)
    rec = fetch_live_target_tle(25544, force_refresh=force_refresh, allow_stale_fallback=True)
    sat = satrec_from_tle(rec["tle1"], rec["tle2"])

    offsets = np.linspace(0.0, float(track_minutes) * 60.0, max(2, int(track_points)))
    r_arr, v_arr, errs = propagate_teme_array_m(sat, now, offsets)
    if np.any(errs != 0):
        raise RuntimeError("SGP4 propagation failed for ISS live telemetry")

    geo_now = teme_to_geodetic(r_arr[0], now)
    elems_now = orbital_elements_from_state(r_arr[0], v_arr[0])
    r_sun_now = sun_position(seconds_since_j2000(now))
    iss_sunlit_now = _earth_shadow_factor(r_arr[0], r_sun_now) > 0.5

    ground_track: List[Dict[str, Any]] = []
    for idx, dt_s in enumerate(offsets):
        pt_t = now + timedelta(seconds=float(dt_s))
        g = teme_to_geodetic(r_arr[idx], pt_t)
        pt_sunlit = _earth_shadow_factor(r_arr[idx], r_sun_now) > 0.5
        ground_track.append(
            {
                "t_offset_s": round(float(dt_s), 1),
                "latitude_deg": round(g["latitude_deg"], 4),
                "longitude_deg": round(g["longitude_deg"], 4),
                "altitude_km": round(g["altitude_km"], 2),
                "sunlit": bool(pt_sunlit),
            }
        )

    return {
        "id": "iss",
        "name": rec["name"],
        "norad_id": 25544,
        "agency": "NASA / Roscosmos / ESA / JAXA / CSA",
        "category": "Crewed Space Station",
        "region": "Low Earth Orbit (LEO)",
        "status": "ACTIVE — Continuously Crewed since Nov 2000",
        "freshness": rec.get("freshness"),
        "tle_epoch_utc": rec.get("tle_epoch_utc"),
        "tle_age_hours": rec.get("tle_age_hours"),
        "epoch_utc": now.isoformat(),
        "sunlit": bool(iss_sunlit_now),
        "sub_solar": sub_solar_point(now),
        "geodetic": geo_now,
        "orbital_elements": elems_now,
        "ground_track": ground_track,
    }


def get_all_missions(
    now_utc: Optional[datetime] = None,
    use_horizons: bool = False,
    include_iss: bool = True,
) -> Dict[str, Any]:
    """Return live telemetry for all iconic Space Lab missions."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    missions: List[Dict[str, Any]] = [
        compute_deep_space_telemetry("voyager-1", now, use_horizons=use_horizons),
        compute_deep_space_telemetry("voyager-2", now, use_horizons=use_horizons),
        compute_deep_space_telemetry("new-horizons", now, use_horizons=use_horizons),
        _compute_jwst_telemetry(now),
        _compute_parker_telemetry(now),
    ]

    iss_data = None
    iss_warning = None
    if include_iss:
        try:
            iss_data = fetch_iss_live_telemetry(force_refresh=False, track_minutes=92, track_points=48)
        except Exception as exc:
            iss_warning = str(exc)

    return {
        "generated_at_utc": now.isoformat(),
        "missions": missions,
        "iss": iss_data,
        "iss_warning": iss_warning,
    }


def get_mission_by_id(
    mission_id: str,
    now_utc: Optional[datetime] = None,
    use_horizons: bool = True,
) -> Dict[str, Any]:
    mid = str(mission_id).strip().lower()
    now = now_utc or datetime.now(timezone.utc)
    if mid in _DEEP_SPACE_PROBES:
        return compute_deep_space_telemetry(mid, now, use_horizons=use_horizons)
    if mid == "jwst":
        return _compute_jwst_telemetry(now)
    if mid in ("parker", "parker-solar-probe"):
        return _compute_parker_telemetry(now)
    if mid == "iss":
        return fetch_iss_live_telemetry(force_refresh=True)
    raise KeyError(f"Mission {mission_id!r} not found")
